import copy
import math
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional.mse_loss as MSE
import torchvision


# =============================================================================
# Default Config
# =============================================================================

class Cfg:
    obs_horizon = 2        # frames of observation history
    pred_horizon = 16      # action chunk length (must be divisible by 4 for the U-Net)
    action_horizon = 8     # actions executed before replanning
    action_dim = 2
    proprio_dim = 2
    img_size = 96
    crop = 84
    vision_feat_dim = 256
    num_flow_steps = 10    # Euler steps at inference
    t_sampling = "uniform" # or "logit_normal"
    batch_size = 64
    lr = 1e-4
    weight_decay = 1e-6
    ema_decay = 0.999
    epochs = 300

# =============================================================================
# Normalization: map each dim to [-1, 1] using dataset min/max
# =============================================================================

class Normalizer:
    def __init__(self, data: torch.Tensor):  # data: (N, D)
        self.min = data.min(0).values
        self.scale = (data.max(0).values - self.min).clamp(min=1e-6)

    def normalize(self, x):
        return 2 * (x - self.min.to(x.device)) / self.scale.to(x.device) - 1

    def unnormalize(self, x):
        return (x + 1) / 2 * self.scale.to(x.device) + self.min.to(x.device)

# =============================================================================
# Dataset: slices demonstrations into (obs history, future action chunk) pairs
# =============================================================================

class DemoDataset(torch.utils.data.Dataset):
    """
    episodes: list of dicts, each with
        "image":     uint8 tensor (T, 3, 96, 96)
        "agent_pos": float tensor (T, proprio_dim)
        "action":    float tensor (T, action_dim)
    """

    def __init__(self, episodes, cfg: Cfg):
        self.eps, self.cfg = episodes, cfg
        self.index = [(e, t) for e, ep in enumerate(episodes) for t in range(len(ep["action"]))]
        self.act_norm = Normalizer(torch.cat([ep["action"] for ep in episodes]))
        self.pos_norm = Normalizer(torch.cat([ep["agent_pos"] for ep in episodes]))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        c = self.cfg
        e, t = self.index[i]
        ep = self.eps[e]
        T = len(ep["action"])
        # Past frames t-1, t (clamped at episode start = repeat first frame).
        obs_idx = torch.arange(t - c.obs_horizon + 1, t + 1).clamp(0, T - 1)
        # Future actions t .. t+15 (clamped at episode end = repeat last action).
        act_idx = torch.arange(t, t + c.pred_horizon).clamp(0, T - 1)

        img = ep["image"][obs_idx].float() / 255.0              # (To, 3, 96, 96)
        # Random crop, same offset for all frames in the history.
        y, x = torch.randint(0, c.img_size - c.crop + 1, (2,)).tolist()
        img = img[:, :, y:y + c.crop, x:x + c.crop]

        return {
            "image": img,
            "agent_pos": self.pos_norm.normalize(ep["agent_pos"][obs_idx]),
            "action": self.act_norm.normalize(ep["action"][act_idx]),  # (H, A)
        }

# =============================================================================
# Vision encoder: ResNet-18 with GroupNorm instead of BatchNorm
# =============================================================================

def replace_bn_with_gn(module, features_per_group=16):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(child.num_features // features_per_group, child.num_features))
        else:
            replace_bn_with_gn(child, features_per_group)
    return module

class VisionEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        resnet = torchvision.models.resnet18(weights=None)
        resnet.fc == nn.Identity()
        self.backbone = replace_bn_with_gn(resnet)
        self.proj = nn.Linear(512, out_dim)

    def forward(self, x):
        return self.proj(self.backbone(x))

# =============================================================================
# Velocity network: 1D temporal U-Net with FiLM conditioning
# =============================================================================


class SinusoidalEmb(nn.Module):
    """
        Sinusoidal Embedding For Flow Time In A Flow Matching Policy

        Takes In Flow Time t and returns a vector
        [sin(w_i*t), cos(w_i,t)] for all frequencies w_i
    """
    def __init__(self, dim):
        """
            Initialize Sinusoidal Embedding

            Inputs: dim (int)
                Dimension of time embedding vector

        """
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
            Return Sinusoidal Embedding Given Flow Time t

            Inputs: t (float)
                time from 0 to 1

            Output: (torch.tensor)
                time embedding vector

        """

        # 
        half = self.dim // 2
        fmax = 10000
        freqs = torch.exp(-math.log(fmax) * torch.arange(half, device=t.device) / half)
        args = (t[:, None] * 1000.0) * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)

class ResBlock1D(nn.Module):
    """
        Block of convolutional layers with a skip connection
    """
    def __init__(self, cin, cout, cond_dim, k=5):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(cin, cout, k , padding=k // 2),
            nn.GroupNorm(8, cout),
            nn.Mish()
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(cin, cout, k , padding=k // 2),
            nn.GroupNorm(8, cout),
            nn.Mish()
        )
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(x)
        scale, shift = self.film(cond).unsqueeze(-1).chunt(2, dim=1)
        h = h * (1 + scale) + shift
        return self.conv2(h) + self.skip(x)

    

class VelocityUNet(nn.Module):
    """
        U-Net to predict flow velocity given current estimated action, conditioned on observations
    """
    
    def __init__(self, action_dim, obs_cond_dim, u_dims=(128, 256, 512), t_dim=128):
        """
            Initialize Sinusoidal Embedding
    
            Inputs:
                    action_dim (int)
                        dimensions of the action space
                    obs_cond_dim (int)
                        dimensions of the conditioned observation space
                    u_dims (tuple of (int))
                        dimensions of each vertical layer of the U-Net, tuple length defines the number of layers
                    t_dim (int)
                        dimensions of the time embedding
        """
        super().__init__()

        # time embedding
        self.t_emb = nn.Sequential(
            SinusoidalEmb(t_dim),
            nn.Linear(t_dim, 4 * t_dim),
            nn.Mish(),
            nn.Linear(4 * t_dim, t_dim)
            )

        # conditioning dimensions
        cond_dim = obs_cond_dim + t_dim 

        # 
        layer_input_dim = [action_dim, *u_dims] # order of input sizes

        self.down = nn.ModuleList()
        for i in range(len(u_dims)):
            last = i == len(u_dims) - 1 # true if last element in u_dims

            self.down.append(nn.ModuleList([
                ResBlock1D(layer_input_dim[i], layer_input_dim[i + 1], cond_dim),
                ResBlock1D(layer_input_dim[i + 1], layer_input_dim[i + 1], cond_dim),
                nn.Identity() if last else nn.Conv1d(layer_input_dim[i + 1], layer_input_dim[i + 1], 3, stride=2, padding=1)
            ]))

        self.mid = nn.ModuleList([ResBlock1D(u_dims[-1], u_dims[-1], cond_dim) for _ in range(2)])

        self.up = nn.ModuleList()
        for i in reversed(range(len(u_dims))):
            self.up.append(nn.ModuleList([
                ResBlock1D(layer_input_dim[i], layer_input_dim[i - 1], cond_dim),
                ResBlock1D(layer_input_dim[i - 1], layer_input_dim[i - 1], cond_dim),
                nn.Identity() if last else nn.Conv1d(layer_input_dim[i - 1], layer_input_dim[i - 1], 3, stride=2, padding=1)
            ]))

        self.out = nn.Sequential(
            nn.Conv1d(u_dims[0], u_dims[0], 5, padding=2), 
            nn.GroupNorm(8, u_dims[0]), 
            nn.Mish(),
            nn.Conv1d(u_dims[0], action_dim, 1)
            )

    def forward(self, x, t, obs_cond):

        x = x.transpose(1,2)
        cond = torch.cat([self.t_emb(t), obs_cond], dim=-1)
        skips = []
        for r1, r2, down_sample in self.down:
            x = r2(r1(x, cond), cond)
            skips.append(x)
            x = down_sample(x)

        for r in self.mid:
            x = r(x, cond)

        for r1, r2, up_sample in self.up:
            x = torch.cat([x, skips.pop])    
            x = upsample(r2(r1(x, cond), cond))

        out = self.out(x).transpose(1,2)

        return x

# =============================================================================
# The policy: observation encoder + velocity field + flow matching loss + sampler
# =============================================================================

class FlowMatchingPolicy(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.vision = VisionEncoder(cfg.vision_feat_dim)
        obs_cond_dim = cfg.obs_horizon * (cfg.vision_feat_dim + cfg.proprio_dim)
        self.velocity = VelocityUNet(cfg.action_dim, obs_cond_dim)

    def encode_obs(self, image, agent_pos):
        Batch_size, Obs_horizon = image.shape[:2]
        features = self.vision(image.flatten(0, 1))
        features = features.view(Batch_size, Obs_horizon, -1)

        return torch.cat([features, agent_pos], dim=-1).flatten(1)

    def sample_t(self, batch_size, device):
        if self.cfg.t_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(batch_size, device=device))
        return torch.rand(batch_size, device=device)

    def loss(self, batch):
        x1 = batch["action"]
        cond = self.encode_obs(batch["image"], batch["agent_pos"])
        x0 = torch.randn_like(x1)
        t = self.sample_t(x1.shape[0], x1.device)
        tt = t[:, None, None]
        xt = (1 - tt) * x0 + tt * x1
        v_target = x1 - x0
        v_pred = self.velocity(xt, t, cond)

        return MSE(v_pred, v_target)


    @torch.no_grad()
    def forward(self, image, agent_pos, steps=None):
        """
            Integrate the velocity field starting from noise (t=0) to an an action chunk (t=1)
        """
        steps = steps or self.cfg.num_steps
        cond = self.encode_obs(image, agent_pos)
        batch_size = cond.shape[0]
        x = torch.randn(batch_size, self.cfg.pred_horizon, self.cfg.action_dim, device=cond.device)
        dt = 1.0/steps
        for k in range(steps):
            t = torch.full((batch_size,), k * dt, device=cond.device)
            x = x + dt * self.velocity(x, t, cond)

        return x.clamp(-1, 1)


# =============================================================================
# EMA of weights (used for evaluation / deployment)
# =============================================================================

class EMA:
    """
        Exponential Moving Average

        For use in stabilizing model parameter updates
    """
    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.model.parameters())


# =============================================================================
# Training
# =============================================================================

def train(episodes, cfg: Cfg, device="cuda", max_steps=None, on_epoch_end=None):
    ds = DemoDataset(episodes, cfg)
    dl = torch.torch.utils.data.DataLoader(ds, batchsize=cfg.batch_size, shuffle=True, 
                                           num_workers=4, drop_last=True, persistent_workers=True)
    policy = FlowMatchingPolicy(cfg).to(device)
    ema = EMA(policy, cfg.ema_decay)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total, pct_start=0.02)

    step = 0
    for epoch in range(cfg.epochs):
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            loss = policy.loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            ema.update(policy)
            step += 1
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {loss.item():.4f}")
            if max_steps and step >= max_steps:
                return ema.model, ds.act_norm, ds.pos_norm
        if on_epoch_end is not None:
            on_epoch_end(epoch, ema.model, ds.act_norm, ds.pos_norm)
    return ema.model, ds.act_norm, ds.pos_norm

# =============================================================================
# Deployment: receding-horizon controller
# =============================================================================]

class Controller:
    def __init__(self, policy, act_norm, pos_norm, cfg: Cfg, device="cuda"):
        self.policy, self,act_norm, self.pos_norm = policy.eval(), act_norm, pos_norm
        self.cfg, self.device = cfg, device
        self.obs = deque(maxlen=cfg.obs_horizon)
        self.plan = deque()

    def reset(self):
        self.obs.clear()
        self.plan.clear()

    def act(self, image_uint8, agent_pos):
        cfg = self.cfg
        new_obs = (image_uint8.float() / 255.0, agent_pos.float())
        self.obs.append(new_obs)
        while len(self.obs) < cfg.obs_horizon: # pad history at start
            self.obs.appendleft(new_obs)

        if not self.plan:
            off = (cfg.img_size - cfg.crop) // 2
            img = torch.stack([im for im, _ in self.obs])[:, :, off:off + cfg.crop, off:off + cfg.crop]
            pos = self.pos_norm.normalize(torch.stack([p for _, p in self.obs]))
            chunk = self.policy.sample(img[None].to(self.device), pos[None].to(self.device))[0]
            chunk = self.act_norm.unnormalize(chunk).cpu()
            self.plan.extend(chunk[:cfg.action_horizon])

        return self.plan.popleft()

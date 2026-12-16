import torch
import torch.nn as nn

## Time Embedding

## Image Encoder

class ImageEncoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        resnet = torchvision.models.resnet18(weights=None)
        resnet.fc == nn.Identity()
        self.backbone = replace_bn_with_gn(resnet)

    def forward(self, x):
        return self.proj(self.backbone(x))

## Velocity U-Net

class VelocityUNet(nn.Module):
    def __init__():
        super().__init__()

        in_dims = action_dims + image_dims
        out_dims = action_dims

        d1 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)
        d2 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)
        d3 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)
        m1 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)
        u1 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)
        u2 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)
        u3 = nn.Conv2d(in_dims, out_dims, kernel_size=5, device = device)

    def forward(obs):
        # vision encoder
        vision(obs.image)

        # combine vision encoding + agent_pos

        # time embedding
        obs_cond = concat()

        # combine time embedding + 

        # evaluate UNet
        for down in downs:
            x = down(x)
            skip.append(x)

        x = m(x)

        for up in ups:
            x = torch.concat(x,skip.pop())
            x = up(x)

        return x

## Flow Matching Policy

class FlowMatchingPolicy(nn.Module):
    def __init__():
        steps = steps
        velocity_Network = VelocityUNet(nn.Module)

    def forward(obs):
        # create image embedding
        obs_cond = vision_encoder(obs.image)

        # initial random state vector
        x0 = torch.random_like(obs.agent_pos)

        # evaluate velocity network for N steps
        for step in range(0,steps):
            v = velocity_Network(obs,step/(steps-1))
            x = x + v*(1/step)

        return x




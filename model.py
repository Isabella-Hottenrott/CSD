import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ConvBlock(nn.Module):
    """Two convolutions with BatchNorm and ReLU."""
    
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNetLite(nn.Module):
    """
    Lightweight U-Net for heatmap prediction.
    
    Architecture:
        Encoder: 4 downsampling blocks (1→32→64→128→256 channels)
        Decoder: 4 upsampling blocks with skip connections
        Output: 1 channel heatmap (same size as input)
    
    ~2M parameters, trains in minutes on GPU.
    """
    
    def __init__(self, in_channels=1, base_channels=32):
        super().__init__()
        
        c = base_channels  # 32
        
        # Encoder (downsampling path)
        self.enc1 = ConvBlock(in_channels, c)      # 1 → 32
        self.enc2 = ConvBlock(c, c * 2)            # 32 → 64
        self.enc3 = ConvBlock(c * 2, c * 4)        # 64 → 128
        self.enc4 = ConvBlock(c * 4, c * 8)        # 128 → 256
        
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = ConvBlock(c * 8, c * 16)  # 256 → 512
        
        # Decoder (upsampling path)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, stride=2)
        self.dec4 = ConvBlock(c * 16, c * 8)       # 512 → 256 (concat with enc4)
        
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, stride=2)
        self.dec3 = ConvBlock(c * 8, c * 4)        # 256 → 128 (concat with enc3)
        
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, stride=2)
        self.dec2 = ConvBlock(c * 4, c * 2)        # 128 → 64 (concat with enc2)
        
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, stride=2)
        self.dec1 = ConvBlock(c * 2, c)            # 64 → 32 (concat with enc1)
        
        # Final output layer
        self.final = nn.Conv2d(c, 1, 1)            # 32 → 1
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: [B, 1, H, W] input image
            
        Returns:
            [B, 1, H, W] heatmap logits (apply sigmoid for probabilities)
        """
        # Encoder
        e1 = self.enc1(x)                          # [B, 32, H, W]
        e2 = self.enc2(self.pool(e1))              # [B, 64, H/2, W/2]
        e3 = self.enc3(self.pool(e2))              # [B, 128, H/4, W/4]
        e4 = self.enc4(self.pool(e3))              # [B, 256, H/8, W/8]
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))         # [B, 512, H/16, W/16]
        
        # Decoder with skip connections
        d4 = self.up4(b)                           # [B, 256, H/8, W/8]
        d4 = self._match_size(d4, e4)              # Handle size mismatch
        d4 = self.dec4(torch.cat([d4, e4], dim=1)) # [B, 256, H/8, W/8]
        
        d3 = self.up3(d4)                          # [B, 128, H/4, W/4]
        d3 = self._match_size(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1)) # [B, 128, H/4, W/4]
        
        d2 = self.up2(d3)                          # [B, 64, H/2, W/2]
        d2 = self._match_size(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1)) # [B, 64, H/2, W/2]
        
        d1 = self.up1(d2)                          # [B, 32, H, W]
        d1 = self._match_size(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1)) # [B, 32, H, W]
        
        # Output
        out = self.final(d1)                       # [B, 1, H, W]
        return out
    
    def _match_size(self, x, target):
        """Crop or pad x to match target size (handles odd dimensions)."""
        if x.shape[2:] != target.shape[2:]:
            x = F.interpolate(x, size=target.shape[2:], mode='bilinear', align_corners=False)
        return x


def extract_peaks(heatmap, threshold=0.3, nms_radius=15):
    """
    Extract triple point coordinates from predicted heatmap.
    
    Uses non-maximum suppression (NMS) to find local peaks.
    
    Args:
        heatmap: [H, W] numpy array or tensor (after sigmoid, values in [0,1])
        threshold: Minimum confidence to be considered a detection
        nms_radius: Suppress nearby peaks within this radius
        
    Returns:
        List of (x, y, score) tuples, sorted by score descending
    """
    # Convert to numpy if tensor
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.detach().cpu().numpy()
    
    H, W = heatmap.shape
    
    # Apply NMS using max pooling
    heatmap_tensor = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0).float()
    kernel_size = 2 * nms_radius + 1
    padding = nms_radius
    
    local_max = F.max_pool2d(heatmap_tensor, kernel_size, stride=1, padding=padding)
    local_max = local_max.squeeze().numpy()
    
    # Crop to original size if needed
    local_max = local_max[:H, :W]
    
    # Peaks = points that are local maxima AND above threshold
    peaks_mask = (heatmap >= threshold) & (heatmap == local_max)
    
    # Get coordinates
    ys, xs = np.where(peaks_mask)
    scores = heatmap[ys, xs]
    
    # Sort by score descending
    order = np.argsort(-scores)
    
    peaks = [(float(xs[i]), float(ys[i]), float(scores[i])) for i in order]
    return peaks

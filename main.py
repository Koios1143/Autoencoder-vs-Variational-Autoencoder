import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image, make_grid
import matplotlib.pyplot as plt

# ========= Config =========
LATENT_DIM = 10          # 設 2 維方便之後如果你想畫 latent space
BATCH_SIZE = 128
EPOCHS_AE = 20
EPOCHS_VAE = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULT_DIR = "results_ae_vae"
os.makedirs(RESULT_DIR, exist_ok=True)


# ========= Models =========

class AE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28*28, 400),
            nn.ReLU(True),
            nn.Linear(400, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 400),
            nn.ReLU(True),
            nn.Linear(400, 28*28),
            nn.Sigmoid()
        )

    def encode(self, x):
        z = self.encoder(x)
        return z

    def decode(self, z):
        x_hat = self.decoder(z)
        return x_hat

    def forward(self, x):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


class VAE(nn.Module):
    def __init__(self, latent_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 400)
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 400)
        self.fc_out = nn.Linear(400, 28*28)

    def encode(self, x):
        h = F.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.fc_dec(z))
        x_hat = torch.sigmoid(self.fc_out(h))
        return x_hat

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


# ========= Losses =========

def loss_ae(recon_x, x):
    # BCE reconstruction loss
    return F.binary_cross_entropy(recon_x, x, reduction='sum') / x.size(0)


def loss_vae(recon_x, x, mu, logvar):
    # Reconstruction loss
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum') / x.size(0)
    # KL divergence term (per batch averaged)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return BCE + KLD, BCE, KLD


# ========= Data =========

def get_dataloaders():
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader


# ========= Training loops =========

def train_ae(model, train_loader, epochs=5, ckpt_path="ae_mnist.pth"):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for epoch in range(1, epochs+1):
        total_loss = 0
        for x, _ in train_loader:
            x = x.view(x.size(0), -1).to(DEVICE)
            optimizer.zero_grad()
            recon, _ = model(x)
            loss = loss_ae(recon, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        print(f"[AE] Epoch {epoch}/{epochs} - Loss: {avg_loss:.4f}")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[AE] Saved to {ckpt_path}")


def train_vae(model, train_loader, epochs=5, ckpt_path="vae_mnist.pth"):
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for epoch in range(1, epochs+1):
        total_loss = 0
        total_bce = 0
        total_kld = 0
        for x, _ in train_loader:
            x = x.view(x.size(0), -1).to(DEVICE)
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss, BCE, KLD = loss_vae(recon, x, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_bce += BCE.item() * x.size(0)
            total_kld += KLD.item() * x.size(0)
        avg_loss = total_loss / len(train_loader.dataset)
        avg_bce = total_bce / len(train_loader.dataset)
        avg_kld = total_kld / len(train_loader.dataset)
        print(f"[VAE] Epoch {epoch}/{epochs} - Loss: {avg_loss:.4f}, BCE: {avg_bce:.4f}, KLD: {avg_kld:.4f}")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[VAE] Saved to {ckpt_path}")


# ========= Visualization =========

def show_reconstructions(model, test_loader, is_vae=False, n=8, prefix="ae"):
    model.eval()
    x, _ = next(iter(test_loader))
    x = x.to(DEVICE)
    x_flat = x.view(x.size(0), -1)

    with torch.no_grad():
        if is_vae:
            recon, _, _ = model(x_flat)
        else:
            recon, _ = model(x_flat)

    x = x[:n]
    recon = recon.view(-1, 1, 28, 28)[:n]

    comparison = torch.cat([x, recon])
    grid = make_grid(comparison, nrow=n)
    save_image(grid, os.path.join(RESULT_DIR, f"{prefix}_recon.png"))
    print(f"Saved {prefix}_recon.png")


def sample_random(model_ae, model_vae, num_samples=64, prefix="sample"):
    model_ae.eval()
    model_vae.eval()

    # 亂 sample latent
    z_ae = torch.randn(num_samples, LATENT_DIM).to(DEVICE)
    z_vae = torch.randn(num_samples, LATENT_DIM).to(DEVICE)

    with torch.no_grad():
        x_ae = model_ae.decode(z_ae).view(-1, 1, 28, 28)
        x_vae = model_vae.decode(z_vae).view(-1, 1, 28, 28)

    grid_ae = make_grid(x_ae, nrow=int(math.sqrt(num_samples)))
    grid_vae = make_grid(x_vae, nrow=int(math.sqrt(num_samples)))

    save_image(grid_ae, os.path.join(RESULT_DIR, f"{prefix}_ae.png"))
    save_image(grid_vae, os.path.join(RESULT_DIR, f"{prefix}_vae.png"))
    print(f"Saved {prefix}_ae.png and {prefix}_vae.png")


def interpolate_between_two(model_ae, model_vae, test_loader, steps=10, prefix="interp"):
    model_ae.eval()
    model_vae.eval()

    x, _ = next(iter(test_loader))
    x = x.to(DEVICE)[:2]  # 取 2 張圖
    x_flat = x.view(x.size(0), -1)

    with torch.no_grad():
        # AE latent
        _, z_ae = model_ae(x_flat)
        z1_ae, z2_ae = z_ae[0], z_ae[1]

        # VAE latent (用 mu 當代表點)
        mu_vae, logvar_vae = model_vae.encode(x_flat)
        z1_vae, z2_vae = mu_vae[0], mu_vae[1]

        # 建立 interpolation
        alphas = torch.linspace(0, 1, steps).to(DEVICE)
        interps_ae = []
        interps_vae = []

        for a in alphas:
            z_a = (1 - a) * z1_ae + a * z2_ae
            z_v = (1 - a) * z1_vae + a * z2_vae
            interps_ae.append(model_ae.decode(z_a.unsqueeze(0)))
            interps_vae.append(model_vae.decode(z_v.unsqueeze(0)))

        interps_ae = torch.cat(interps_ae, dim=0).view(-1, 1, 28, 28)
        interps_vae = torch.cat(interps_vae, dim=0).view(-1, 1, 28, 28)

    grid_ae = make_grid(interps_ae, nrow=steps)
    grid_vae = make_grid(interps_vae, nrow=steps)

    save_image(grid_ae, os.path.join(RESULT_DIR, f"{prefix}_ae.png"))
    save_image(grid_vae, os.path.join(RESULT_DIR, f"{prefix}_vae.png"))
    print(f"Saved {prefix}_ae.png and {prefix}_vae.png")


# ========= Main =========

def main():
    train_loader, test_loader = get_dataloaders()

    ae = AE(latent_dim=LATENT_DIM).to(DEVICE)
    vae = VAE(latent_dim=LATENT_DIM).to(DEVICE)

    ae_ckpt = "ae_mnist.pth"
    vae_ckpt = "vae_mnist.pth"

    # 如果 checkpoint 存在就直接載入，不存在才訓練
    if os.path.exists(ae_ckpt):
        ae.load_state_dict(torch.load(ae_ckpt, map_location=DEVICE))
        print("[AE] Loaded pretrained weights.")
    else:
        print("[AE] No checkpoint found, training...")
        train_ae(ae, train_loader, epochs=EPOCHS_AE, ckpt_path=ae_ckpt)

    if os.path.exists(vae_ckpt):
        vae.load_state_dict(torch.load(vae_ckpt, map_location=DEVICE))
        print("[VAE] Loaded pretrained weights.")
    else:
        print("[VAE] No checkpoint found, training...")
        train_vae(vae, train_loader, epochs=EPOCHS_VAE, ckpt_path=vae_ckpt)

    # 重建圖比較
    show_reconstructions(ae, test_loader, is_vae=False, prefix="ae")
    show_reconstructions(vae, test_loader, is_vae=True, prefix="vae")

    # 亂 sample latent 比較
    sample_random(ae, vae, num_samples=64, prefix="random")

    # latent interpolation 比較
    interpolate_between_two(ae, vae, test_loader, steps=10, prefix="interp")


if __name__ == "__main__":
    main()

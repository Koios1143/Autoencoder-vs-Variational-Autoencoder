# Autoencoder vs Variational Autoencoder

When understanding what are autoencoder and variational autoencoder, there's a question in my mind. To solve this question, I decide to code and generate some graphs to convince myself.

Autoencoder is an architecture that contains Encoder and Decoder. The encoder network will transform a given input into a (usually smaller) latent (or code), then decoder will try to reconstruct the image given that latent.

By training the Autoencoder, we can have a nice yet lighter representation of source data (we choose image here for simple visualization).

While latent can be serve for many downstream tasks after training an autoencoder, **autoencoder cannot generate image**, is often mentioned in many articles and papers.

Variational Autoencoder on the other hand, by formulate the latent with probability distribution (or say that is variational inference), **VAE is able to generate image**.

VAE can be regard as an autoencoder, we can generate image with VAE's decoder network by sampling latent with normal distribution as decoder's input. Yet, it is also possible to generate a random latent to autoencoder's decoder network, and therefore gain a "generated" image.

***Then why the autoencoder cannot generate image?***

We can explain this from 2 perspectives.

1. Because autoencoder did not model $p(x)$ or $p(x \mid z)$, and cannot sample data from that distribution
2. Latent space in autoencoder is usually discontinuous, and thus, lots of letent cannot generate nice images (data)

For (1), since that is definition, so we just take it. But for (2), I'm curious what will happened if I "generate" images from autoencoder like how we generate images in VAE. Therefore, this tiny project be done.

## Build Project

To run the training by yourself, install python packages in requirement.txt

```bash
pip install -r requirements.txt
```

Then you can run the main.py to train your own model (Note that if the model checkpoint exists, it won't train but only inference).

## Results

This experiment only test on MNIST dataset.

***Reconstruction Results***

> Given an original image, forward both encoder and decoder to get the reconstruction result

Both Autoencoder and VAE works well on reconstruction.

| Autoencoder | Variational Autoencoder |
| :---------: | :---------------------: |
| ![](./results_ae_vae/ae_recon.png) | ![](./results_ae_vae/vae_recon.png) |

***Interpolation Results***

> Interpolate between two sample images

Both Autoencoder and VAE works well on interpolation. 

| Autoencoder | Variational Autoencoder |
| :---------: | :---------------------: |
| ![](./results_ae_vae/interp_ae.png) | ![](./results_ae_vae/interp_vae.png) |

***Random Sample Results***

> Random sample latent, then forward through decoder to get the generate image

As we can see, autoencoder "generate" nonsence results, while VAE can still generate images that can be recognized.

| Autoencoder | Variational Autoencoder |
| :---------: | :---------------------: |
| ![](./results_ae_vae/random_ae.png) | ![](./results_ae_vae/random_vae.png) |


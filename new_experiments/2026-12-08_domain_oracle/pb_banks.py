"""
Prompt banks D_text for idea 2's domain signature u(x) = softmax(z^T D_text / tau_d), encoded once with CLIP's text
tower (CPU) and cached in pb_tables/.

    from pb_banks import bank_embeddings
    D = bank_embeddings('ImageNetC5K', 'generic20')    # (K, 512) float32, rows L2-normalised

Banks:
    paste5     the five prompts of the proposal
    generic20  generic degradation / style prompts (written knowing ImageNet-C's corruption types: optimistic)
    named      one prompt per test domain name: uses the test set's domain list (semi-oracle, not eligible for G2)
"""
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'pb_tables')
CLIP_ROOT = '/home/liyana/priyank/.cache/clip'
CLIP_NAME = {'clip_vitbase16': 'ViT-B/16', 'clip_vitbase32': 'ViT-B/32'}

PASTE5 = ['a blurry photo', 'a sketch', 'a snowy image', 'a painting', 'a low-contrast photo']
GENERIC20 = ['a blurry photo', 'an out-of-focus photo', 'a photo with motion blur', 'a noisy photo',
             'a grainy photo', 'a pixelated photo', 'a low-resolution photo', 'a jpeg-compressed photo with artifacts',
             'a low-contrast photo', 'an overexposed photo', 'a dark photo', 'a foggy photo', 'a snowy photo',
             'a photo through frosted glass', 'a rainy photo', 'a distorted photo', 'a sketch', 'a painting',
             'a cartoon', 'a clean high-quality photo']
NAMED = {
    'ImageNetC5K': None,  # filled from the domain names: 'a photo with <corruption name>'
    'ImageNetVariants': {'rendition': 'an artistic rendition', 'adversarial': 'a natural photo',
                         'sketch': 'a black and white sketch'},
}


def prompts(dataset, bank, domain_names):
    if bank == 'paste5':
        return PASTE5
    if bank == 'generic20':
        return GENERIC20
    if bank == 'named':
        m = NAMED.get(dataset)
        if m is None:
            return [f"a photo with {d.replace('_', ' ')}" for d in domain_names]
        return [m[d] for d in domain_names]
    raise ValueError(bank)


def bank_embeddings(dataset, bank, model, domain_names):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'{dataset}_{bank}_text.npy')
    if not os.path.exists(path):
        import clip
        net, _ = clip.load(CLIP_NAME[model], device='cpu', download_root=CLIP_ROOT)
        with torch.no_grad():
            t = net.encode_text(clip.tokenize(prompts(dataset, bank, domain_names))).float()
        np.save(path, (t / t.norm(dim=1, keepdim=True)).numpy())
    return np.load(path).astype(np.float32)

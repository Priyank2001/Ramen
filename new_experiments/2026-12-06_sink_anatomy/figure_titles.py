"""Figure titles of 01_sink_anatomy.ipynb. Each states the finding of its figure (numbers from the executed notebook)."""

T = dict(
    gallery='Relevance sits on a few isolated patches, the same ones for the sink class and the true class, in clean images too',
    lens_rank='No earlier layer ranks the sink images\' true class better; the logit lens is blind before layer 11, even on clean images',
    lens_top1='Intermediate CLS tokens read through the final head are at chance until layer 11, clean images included',
    lens_sink='The sink class leads from the first layer: median rank 350–400 vs about 500 for other images\' final class',
    divergence='Sink images sit further from their clean partner at every layer (centred cos 0.17 vs 0.49 for correct images at layer 12)',
    probe='A probe trained on clean images recovers only 2.6% of sink errors at layer 12, and fewer at every earlier layer',
    keys='Layer 12 gives the best retrieval keys, yet only 8.4% of neighbours share the class once same-photo neighbours are excluded',
    concentration='Relevance maps are as concentrated for sink errors as for correct images, in every corruption',
    overlap='Sink-class and true-class maps of sink errors lie on the object equally (about 0.24, uniform 0.20)',
    patch_drop='Dropping the patches most relevant to the prediction hurts in every corruption, 3.5x more than random overall',
)

# 02_ramen_fixed_broken_heatmaps.ipynb (set after the results)
T_RAMEN = dict(
    fixed="Images Ramen fixes: its adapted encoder looks at almost the same patches as zero-shot; what changes is the class",
    broken="Images Ramen breaks: the same patches again, and Ramen's wrong class is a near neighbour (banana to jackfruit, breakwater to pier)",
    corr="Ramen's encoder update reshapes the map equally for fixed, broken and unchanged images (corr 0.86); only the class change differs",
    overlap="Ramen does not move the map onto the object: the share on the object changes by at most 0.006 in every category",
)

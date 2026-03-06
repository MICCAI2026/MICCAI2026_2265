import json
import open_clip
import torch
import os

# labels = ["Frontal Pole", "Insular Cortex", "Superior Frontal Gyrus", "Middle Frontal Gyrus", 
#             "Inferior Frontal Gyrus, pars triangularis", "Inferior Frontal Gyrus, pars opercularis", 
#             "Precentral Gyrus", "Temporal Pole", "Superior Temporal Gyrus, anterior division", 
#             "Superior Temporal Gyrus, posterior division", "Middle Temporal Gyrus, anterior division", 
#             "Middle Temporal Gyrus, posterior division", "Middle Temporal Gyrus, temporooccipital part", 
#             "Inferior Temporal Gyrus, anterior division", "Inferior Temporal Gyrus, posterior division", 
#             "Inferior Temporal Gyrus, temporooccipital part", "Postcentral Gyrus", "Superior Parietal Lobule", 
#             "Supramarginal Gyrus, anterior division", "Supramarginal Gyrus, posterior division", "Angular Gyrus", 
#             "Lateral Occipital Cortex, superior division", "Lateral Occipital Cortex, inferior division", 
#             "Intracalcarine Cortex", "Frontal Medial Cortex", 
#             "Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex)", "Subcallosal Cortex", 
#             "Paracingulate Gyrus", "Cingulate Gyrus, anterior division", "Cingulate Gyrus, posterior division", 
#             "Precuneous Cortex", "Cuneal Cortex", "Frontal Orbital Cortex", "Parahippocampal Gyrus, anterior division", 
#             "Parahippocampal Gyrus, posterior division", "Lingual Gyrus", "Temporal Fusiform Cortex, anterior division", 
#             "Temporal Fusiform Cortex, posterior division", "Temporal Occipital Fusiform Cortex", 
#             "Occipital Fusiform Gyrus", "Frontal Operculum Cortex", "Central Opercular Cortex", 
#             "Parietal Operculum Cortex", "Planum Polare", "Heschl's Gyrus (includes H1 and H2)", 
#             "Planum Temporale", "Supracalcarine Cortex", "Occipital Pole", 
#             "Left Cerebral White Matter", "Left Cerebral Cortex", "Left Lateral Ventricle", 
#             "Left Thalamus", "Left Caudate", "Left Putamen", "Left Pallidum", "Brain-Stem", 
#             "Left Hippocampus", "Left Amygdala", "Left Accumbens", "Right Cerebral White Matter", 
#             "Right Cerebral Cortex", "Right Lateral Ventricle", "Right Thalamus", "Right Caudate", 
#             "Right Putamen", "Right Pallidum", "Right Hippocampus", "Right Amygdala", "Right Accumbens"]

labels = ["T1-weighted MRI (T1w)", "T2-weighted MRI (T2w)", "T1-weighted MRI with contrast enhancement (T1ce)", "FLAIR MRI", "Proton Density MRI (PD)"]

tokenizer = open_clip.get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')


# template = 'this is a human brain MRI patch including '

template = 'The style of '

# open json file
json_path = "/data/junyan/lab/Multi-Series-SSL/multi_modal_ssl/intensity-style.json"
with open(json_path) as f:
    data = json.load(f)

descriptions = []

for label in labels:
    description = data[label]["Healthy Tissue"]
    revised_description = template + label + ' for healthy tissue is as follows. '
    for key in description.keys():
        if key == 'Gray Matter':
            revised_description += key + ' appears ' + description[key] + '. '
        if key == 'White Matter':
            revised_description += key + ' appears ' + description[key] + '. '
        if key == 'CSF':
            revised_description += 'CSF appears ' + description[key] + '.'
    descriptions.append(revised_description)

for label in labels:
    description_h = data[label]["Healthy Tissue"]
    revised_description = template + label + ' for healthy tissue: '
    for key in description_h.keys():
        if key == 'Gray Matter':
            revised_description += key + ' appears ' + description_h[key] + ', '
        if key == 'White Matter':
            revised_description += key + ' appears ' + description_h[key] + ', '
        if key == 'CSF':
            revised_description += 'CSF appears ' + description_h[key] + '. '
    description_t = data[label]["Glioma"]
    revised_description = revised_description + 'And for glioma: '
    for key in description_t.keys():
        if key == 'Enhancing Core':
            revised_description += key + ' appears ' + description_t[key] + ', '
        if key == 'Necrosis':
            revised_description += key + ' appears ' + description_t[key] + ', '
        if key == 'Edema':
            revised_description += key + ' appears ' + description_t[key] + '. '
    descriptions.append(revised_description)

for d in descriptions:
    print(d)
    # count words
    word_count = len(d.split())
    print(word_count)

texts, _ = tokenizer(descriptions, context_length=64, return_offsets_mapping=False)
print(texts.shape)


# save the embedding as .pth
torch.save(texts, 'atlas_token_mri_style_gpt5.pth')
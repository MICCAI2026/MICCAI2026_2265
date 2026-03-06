import os
import random
from monai.data import Dataset
import numpy as np
from scipy.ndimage import binary_dilation, binary_fill_holes
from monai.transforms import (
    EnsureChannelFirstd,
    Compose,
    LoadImage,
    LoadImaged,
    NormalizeIntensityd,
    ScaleIntensityRangePercentilesd,
    ToTensord,
    RandCropByPosNegLabeld,
    CropForegroundd,
    Rand3DElasticd,
    Orientationd,
    MapTransform,


)
import numpy as np

class Mask_Origin_Img(MapTransform):
    """
    Mask the input image for MIM.
    """

    def __init__(self, keys, img_size, mask_ratio, patch_size, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        self.mask_ratio = mask_ratio
        self.img_size = img_size 
        self.patch_size = patch_size
        self.patch_num_per_dim = int(img_size//patch_size)
        self.len_keep = round(self.patch_num_per_dim * self.patch_num_per_dim * self.patch_num_per_dim * (1 - self.mask_ratio))

    def __call__(self, data):
        d = dict(data)
        if self.mask_ratio>0:

            f: int = self.patch_num_per_dim
            idx = np.random.rand(f * f * f).argsort()
            idx = idx[:self.len_keep]
            msk = np.array(list(range(f * f * f))) 
            msk = np.where(np.isin(msk,idx),1,0)
            img_0 = d['Anchor_image']
            mask_0 = np.zeros_like(img_0)
            
            for i in range(self.patch_num_per_dim):
                for j in range(self.patch_num_per_dim):
                    for k in range(self.patch_num_per_dim):
                            mask_0[:,i*self.patch_size:(i+1)*self.patch_size,j*self.patch_size:(j+1)*self.patch_size,k*self.patch_size:(k+1)*self.patch_size] = msk[(i*self.patch_num_per_dim*self.patch_num_per_dim)+(j*self.patch_num_per_dim)+k]
            d['Anchor_image'] = img_0 * mask_0
            

        return d


class Set_Img(MapTransform):
    """
    Select Anchor, positive, negtive samples
    """

    def __init__(self, keys, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        
    def __call__(self, data):
        d = dict(data)
        if 'TU' in d['id']:
            modality_names = ["image_t1","image_t1ce","image_t2","image_flair"]
            modality_dict = {"image_t1":0,"image_t1ce":1,"image_t2":2,"image_flair":3}
            d['sample_modality_id'] = [0]
            
        if 'IXI' in d['id']:
            modality_names = ["image_t1","image_t2","image_pd"]
            modality_dict = {"image_t1":0,"image_t2":1,"image_pd":2}
            d['sample_modality_id'] = [1]
           
        if 'HCP1200' in d['id']:
            modality_names = ["image_t1","image_t2"]
            modality_dict = {"image_t1":0,"image_t2":1}
            d['sample_modality_id'] = [2]

        select = random.sample(modality_names,2)
        anchor_modality, positive_modality = select[0], select[1]

        if 'TU' not in d['id']:
            if anchor_modality=='image_t1':
                d['modality_mask'] = [0]
            if anchor_modality=='image_t2':
                d['modality_mask'] = [1]
            if anchor_modality=='image_pd':
                d['modality_mask'] = [2]

        if 'TU' in d['id']:
            if anchor_modality=='image_t1':
                d['modality_mask'] = [3]
            if anchor_modality=='image_t1ce':
                d['modality_mask'] = [4]
            if anchor_modality=='image_t2':
                d['modality_mask'] = [5]
            if anchor_modality=='image_flair':
                d['modality_mask'] = [6]

        d["Anchor_image"] = d["image"][modality_dict[anchor_modality]:modality_dict[anchor_modality]+1]
        d["Anchor"] = anchor_modality
        d["Positive_image"] = d["image"][modality_dict[positive_modality]:modality_dict[positive_modality]+1]
        d["Positive"] = positive_modality

        d['modality_mask'] = np.array([d['modality_mask']])
        d['sample_modality_id'] = np.array([d['sample_modality_id']])

        d.pop('brainmask')

        return d
    
class RandomModalityMix(MapTransform):
    """
    Random Mixing for Positive Anchor
    """

    def __init__(self, keys, p, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)
        self.p = p
        
    def __call__(self, data):
        d = dict(data)
        coefficient_list = [round(i * 0.05, 2) for i in range(1, 20)]
        if 'TU' in d['id']:
            modality_names = ["image_t1","image_t1ce","image_t2","image_flair"]
            modality_dict = {"image_t1":0,"image_t1ce":1,"image_t2":2,"image_flair":3}
            mix_num = random.choice([2,3,4])
            
        if 'IXI' in d['id']:
            modality_names = ["image_t1","image_t2","image_pd"]
            modality_dict = {"image_t1":0,"image_t2":1,"image_pd":2}
            mix_num = random.choice([2,3])
           
        if 'HCP1200' in d['id']:
            modality_names = ["image_t1","image_t2"]
            modality_dict = {"image_t1":0,"image_t2":1}
            mix_num = 2

        d = dict(data)

        if random.random() < self.p:
            
            d["Positive"] = "mix"

            if mix_num==2:
                select_m = random.sample(modality_names,2)
                select_n_0 = random.choice(coefficient_list)
                d["Positive_image"] = (select_n_0 * d["image"][modality_dict[select_m[0]]:modality_dict[select_m[0]]+1,]) + (round(1-select_n_0,2) * d["image"][modality_dict[select_m[1]]:modality_dict[select_m[1]]+1,])
                
            if mix_num==3:
                select_m = random.sample(modality_names,3)
                select_n_0 = random.choice(coefficient_list[0:17])
                coefficient_list_rest1 = [x for x in coefficient_list if x<round(1-select_n_0-0.05,2)]
                select_n_1 = random.choice(coefficient_list_rest1)
                d["Positive_image"] = (select_n_0 * d["image"][modality_dict[select_m[0]]:modality_dict[select_m[0]]+1,]) + (select_n_1 * d["image"][modality_dict[select_m[1]]:modality_dict[select_m[1]]+1,]) + \
                                      (round(1-select_n_0-select_n_1,2) * d["image"][modality_dict[select_m[2]]:modality_dict[select_m[2]]+1,])

            if mix_num==4:
                select_m = random.sample(modality_names,4)
                select_n_0 = random.choice(coefficient_list[0:16])
                coefficient_list_rest1 = [x for x in coefficient_list if x<round(1-select_n_0-0.1,2)]
                select_n_1 = random.choice(coefficient_list_rest1)
                coefficient_list_rest2 = [x for x in coefficient_list if x<(round(1-select_n_0-select_n_1,2))]
                select_n_2 = random.choice(coefficient_list_rest2)
                d["Positive_image"] = (select_n_0 * d["image"][modality_dict[select_m[0]]:modality_dict[select_m[0]]+1,]) + (select_n_1 * d["image"][modality_dict[select_m[1]]:modality_dict[select_m[1]]+1,]) + \
                                      (select_n_2 * d["image"][modality_dict[select_m[2]]:modality_dict[select_m[2]]+1,]) + (round(1-select_n_0-select_n_1-select_n_2,2) * d["image"][modality_dict[select_m[3]]:modality_dict[select_m[3]]+1,])
        
        return d


class UniqueLabeld(MapTransform):
    """
    Convert the data-format to the format that only has unique label value.
    """

    def __init__(self, keys, allow_missing_keys=False):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data):
        d = dict(data)
        
        if 'TU' not in d['id']:
            onehots_health = []
            onehots_involvement = []
            onehots_invasion = []
            for i in range(d["sub"].shape[0]):
                sub_label = np.unique(d["sub"][i]).astype(np.uint8)
                # remove index 0 if exists
                if sub_label[0] == 0:
                    sub_label = sub_label[1:]
                cort_label = np.unique(d["cor"][i]).astype(np.uint8)
                # remove index 0 if exists
                if cort_label[0] == 0:
                    cort_label = cort_label[1:]
                
                labels = np.concatenate((sub_label + 47, cort_label - 1), axis=0)
                onehot_health = np.zeros((69))
                onehot_health[labels] = 1
                onehots_health.append(onehot_health)
                onehots_involvement.append(np.zeros((69)))
                onehots_invasion.append(np.zeros((69)))

            onehots_health = np.array(onehots_health)
            onehots_involvement = np.array(onehots_involvement)
            onehots_invasion = np.array(onehots_invasion)
            d['label_health'] = onehots_health
            d['label_involvement'] = onehots_involvement 
            d['label_invasion'] = onehots_invasion 

            d.pop('sudo_mask')
            d.pop('cor')
            d.pop('sub')
            d.pop('id')
            d.pop('Anchor')
            d.pop('Positive')

            return d
        
        if 'TU' in d['id']:
            onehots_health = []
            onehots_involvement = []
            onehots_invasion = []
            pseudo_mask = np.copy(d["sudo_mask"])
            pseudo_mask = (pseudo_mask == 5).astype(np.uint8)
            pseudo_mask = binary_dilation(pseudo_mask, iterations=5).astype(np.uint8)
            pseudo_mask = binary_fill_holes(pseudo_mask).astype(np.uint8)

            for i in range(d["sub"].shape[0]):
                sub_label = np.unique(d["sub"][i]).astype(np.uint8)
                cort_label = np.unique(d["cor"][i]).astype(np.uint8)
                sub_label = sub_label[sub_label != 0]
                cort_label = cort_label[cort_label != 0]
                labels = np.concatenate((sub_label + 47, cort_label - 1), axis=0) 
                onehot_health = np.zeros(69)      
                onehot_health[labels] = 1
                onehot_involvement = np.zeros(69)
                onehot_invasion = np.zeros(69)
                for idx, label_id in enumerate(labels):
                    # Get mask of this region
                    region_mask = ((d["sub"][i] if label_id >= 48 else d["cor"][i]) == ((label_id - 47) if label_id >= 48 else (label_id+1)))
                    region_mask = region_mask.astype(np.uint8)

                    # Overlap with tumor
                    overlap = np.sum(region_mask * pseudo_mask[i])
                    region_size = np.sum(region_mask)

                    if region_size == 0:
                        continue

                    overlap_ratio = overlap / region_size

                    if overlap_ratio >= 0.5:
                        onehot_invasion[label_id] = 1
                        onehot_health[label_id] = 0
                    elif overlap_ratio > 0.05:
                        onehot_involvement[label_id] = 1
                        onehot_health[label_id] = 0

                onehots_health.append(onehot_health)
                onehots_involvement.append(onehot_involvement)
                onehots_invasion.append(onehot_invasion)

            onehots_health = np.array(onehots_health)
            onehots_involvement = np.array(onehots_involvement)
            onehots_invasion = np.array(onehots_invasion)
            d['label_health'] = onehots_health
            d['label_involvement'] = onehots_involvement 
            d['label_invasion'] = onehots_invasion 

            d.pop('sudo_mask')
            d.pop('id')
            d.pop('Anchor')
            d.pop('Positive')
            d.pop('cor')
            d.pop('sub')

            return d

    
def build_dataset_to_pretrain(dataset_path, input_size) -> Dataset:
    
    train_transforms = Compose(
        [
            LoadImaged(keys=["image", "sudo_mask", "cor", "sub", 'brainmask'], image_only=True),
            EnsureChannelFirstd(keys=["image", "sudo_mask", "cor", "sub", 'brainmask']),
            Orientationd(keys=["image", "sudo_mask", "cor", "sub", 'brainmask'], axcodes='RAS'),
            CropForegroundd(keys=["image", "sudo_mask", "cor", "sub", 'brainmask'],source_key='brainmask'),
            ScaleIntensityRangePercentilesd(keys=["image"], lower=1, upper=99, b_min=0, b_max=1),
            NormalizeIntensityd(keys=["image"]),
            RandCropByPosNegLabeld(
                keys=["image", "sudo_mask", "cor", "sub",'brainmask'],
                label_key='brainmask',
                spatial_size=[input_size, input_size, input_size],
                pos=1,
                neg=0.01,
                num_samples=4 
            ),
            Set_Img(keys=["image"]),
            UniqueLabeld(keys=["cor","sub","sudo_mask"]),
            Mask_Origin_Img(keys=["image"], img_size=input_size, mask_ratio=0.75, patch_size=16),
            ToTensord(keys=["image","Anchor_image","Positive_image","label_health","label_involvement","label_invasion", "modality_mask", "sample_modality_id"], track_meta=False),
            
        ]
    )

    datalist = []
    scan_list = os.listdir(dataset_path)


    for scan in scan_list:
       
        if '_T12CF_' in scan:
            data_sample = {'image':[os.path.join(dataset_path,scan,scan+'_t1.nii.gz'),
                                    os.path.join(dataset_path,scan,scan+'_t1ce.nii.gz'),
                                    os.path.join(dataset_path,scan,scan+'_t2.nii.gz'),
                                    os.path.join(dataset_path,scan,scan+'_flair.nii.gz'),
                                    os.path.join(dataset_path,scan,scan+'_t1.nii.gz')]} 
                
        if 'HCP1200' in scan:
            data_sample = {'image':[os.path.join(dataset_path,scan,scan+'_t1.nii.gz'),
                                        os.path.join(dataset_path,scan,scan+'_t2.nii.gz'),
                                        os.path.join(dataset_path,scan,scan+'_t1.nii.gz'), 
                                        os.path.join(dataset_path,scan,scan+'_t1.nii.gz'), 
                                        os.path.join(dataset_path,scan,scan+'_t1.nii.gz')]} 
            
        if '_T12P_' in scan:
            data_sample = {'image':[os.path.join(dataset_path,scan,scan+'_t1.nii.gz'),
                                        os.path.join(dataset_path,scan,scan+'_t2.nii.gz'),
                                        os.path.join(dataset_path,scan,scan+'_pd.nii.gz'),
                                        os.path.join(dataset_path,scan,scan+'_t1.nii.gz'), 
                                        os.path.join(dataset_path,scan,scan+'_t1.nii.gz')]} 
            
        
        if 'TU' in scan:
            data_sample['sudo_mask'] = os.path.join(dataset_path,scan,scan+'_sudomask.nii.gz')
        if 'HC' in scan:
            data_sample['sudo_mask'] = os.path.join(dataset_path,scan,scan+'_t1.nii.gz') 

        
        data_sample['cor'] = os.path.join(dataset_path,scan,scan+'_cor.nii.gz')
        data_sample['sub'] = os.path.join(dataset_path,scan,scan+'_sub.nii.gz')
        data_sample['brainmask'] = os.path.join(dataset_path,scan,scan+'_brainmask.nii.gz')

        
        data_sample['id'] = scan

        

        datalist.append(data_sample)

    print('Training dataset: number of data: {}'.format(len(datalist)))
    
    dataset_train = Dataset(data=datalist, transform=train_transforms)
    
    return dataset_train


if __name__ == '__main__':
    from torch.utils.data import DataLoader
    import torch
    import SimpleITK as sitk

    db_train = build_dataset_to_pretrain('test_dataset', 96)
    
    trainloader = DataLoader(db_train, batch_size=2, shuffle=True,
                             num_workers=4, pin_memory=True)
    
    for id, inp in enumerate(trainloader):
        inp_t = torch.cat([t['Anchor_image'] for t in inp], dim=0)
        ref_t = torch.cat([t['Positive_image'] for t in inp], dim=0)
        inp_img = torch.cat([t['image'] for t in inp], dim=0)
        inp_lh = torch.cat([t['label_health'] for t in inp], dim=0)
        inp_lio = torch.cat([t['label_involvement'] for t in inp], dim=0)
        inp_liv = torch.cat([t['label_invasion'] for t in inp], dim=0)
        inp_lsty = torch.cat([t["label_modality"] for t in inp], dim=0)
        inp_mms = torch.cat([t["modality_mask"] for t in inp], dim=0) 
        inp_smi = torch.cat([t["sample_modality_id"] for t in inp], dim=0)
        inp_id = []
        for t in inp:
            inp_id = inp_id + t['id']

        
        example1 = sitk.GetImageFromArray(inp_t[0,0])
        sitk.WriteImage(example1,os.path.join('/mnt/liangjw/Multi_serises_SSL_test/view_aug',inp_id[0]+'_Anchor.nii.gz'))
        example2 = sitk.GetImageFromArray(ref_t[0,0])
        sitk.WriteImage(example2,os.path.join('/mnt/liangjw/Multi_serises_SSL_test/view_aug',inp_id[0]+'_Positive.nii.gz'))
        
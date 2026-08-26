import os
os.environ['OMP_NUM_THREADS'] = '8'
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, RandomSampler
import sklearn.metrics as metrics
from sklearn.metrics import roc_auc_score, auc, roc_curve
import matplotlib.pyplot as plt
import pickle
import time
from functools import partial
import sklearn.metrics as metrics
from sklearn.metrics import roc_auc_score, auc, roc_curve
import os
from PIL import Image
from torch.utils.data import TensorDataset
import yaml
import cv2
from sklearn import metrics

from gazeclip_load_infer import tokenize_my
from gazeclip_load_infer import load_my
from peft import LoraConfig, get_peft_model
from load_pretrain_weight import load_pretrained_model_v2

def save_confusion_matrix(confusion_matrix, model_name,num_classes):
    fig, ax = plt.subplots(figsize=(8, 6))  # 增大图像尺寸，避免标签重叠
    im = ax.imshow(confusion_matrix, cmap="Reds")

    threshold = im.norm(confusion_matrix.max()) / 2.
    textcolors = ("black", "white")

    # 设置x轴和y轴的ticks和标签
    ax.set_xticks(np.arange(10))
    ax.set_yticks(np.arange(10))
    ax.set_xticklabels(["StyleGAN3", "DiffFace", "Diffae", "LatDiff", "CollDiff", "DDPM", "FSLSD", "FaceSwapper", "LatTrans", "StyleGAN2"])
    ax.set_yticklabels(["StyleGAN3", "DiffFace", "Diffae", "LatDiff", "CollDiff", "DDPM", "FSLSD", "FaceSwapper", "LatTrans", "StyleGAN2"])

    # 设置刻度标签的方向和对齐方式
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)

    dx = 1 # 右移偏移量，单位为坐标单位
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j + dx, i,  # 通过 j+dx 实现右移
                    confusion_matrix[i, j],
                    ha="right",  # 设置水平对齐方式为右对齐
                    va="center", fontsize=12,
                    color=textcolors[int(im.norm(confusion_matrix[i, j]) > threshold)])

    # 调整x轴标签旋转，避免重叠
    plt.xticks(rotation=45, ha='center')
    # 调整布局以防止标签被剪切
    fig.tight_layout()
    # 保存图像
    plt.savefig(os.path.join(model_name + '_within_dfa.png'))

def unseen_generator(mode,df_name,val_num):
    count_real = 0
    celeba_hq = []
    celeba_hq_lables = []
    val_num = val_num# 1250

    dir_df = '/home/zyn/disk1/DeepfakeNewSplit/DF40'
    df_name_1 = ['simswap','uniface', 'e4s', 'inswap'] #['sd2.1', 'DiT', 'VQGAN', 'SiT'] ['REFace']
    if df_name in df_name_1:
        for type in os.listdir(dir_df + '/' + df_name):
            if type == 'cdf':
                label = 1
                for video_name in os.listdir(dir_df + '/' + df_name + '/' + type + '/frames'):
                    for img in os.listdir(dir_df + '/' + df_name + '/' + type + '/frames/' + video_name):
                        celeba_hq.append(dir_df + '/' + df_name + '/' + type + '/frames/' + video_name + '/' + img)
                        celeba_hq_lables.append(label)
                        count_real += 1
                        if count_real == val_num and mode == 'val':  # 1488 2976
                            break
                    if count_real == val_num and mode == 'val':  # 1488 2976
                        break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break

    df_name_2 = ['sd2.1', 'DiT', 'VQGAN', 'SiT']
    if df_name in df_name_2:
        for type in os.listdir(dir_df + '/' + df_name):
            if type == 'cdf':
                label = 1
                for video_name in os.listdir(dir_df + '/' + df_name + '/' + type + '/Fake_from_Celeb-real'):
                    for img in os.listdir(dir_df + '/' + df_name + '/' + type + '/Fake_from_Celeb-real/' + video_name):
                        celeba_hq.append(
                            dir_df + '/' + df_name + '/' + type + '/Fake_from_Celeb-real/' + video_name + '/' + img)
                        celeba_hq_lables.append(label)
                        count_real += 1
                        if count_real == val_num and mode == 'val':  # 1488 2976
                            break
                    if count_real == val_num and mode == 'val':  # 1488 2976
                        break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break

    df_name_3 = ['REFace']

    idlis = []
    label = 1

    if df_name in df_name_3:

        for type in os.listdir(dir_df + '/' + df_name):

            img_dir = dir_df + '/' + df_name + '/' + type

            for img in os.listdir(img_dir):

                img_list = img.split('_')

                if len(img_list) < 2:
                    continue

                id = img_list[1]

                # 先判断是否已经采样过该identity
                if id in idlis:
                    continue

                # 加入
                celeba_hq.append(
                    img_dir + '/' + img
                )

                celeba_hq_lables.append(label)

                idlis.append(id)

                count_real += 1

                if count_real == val_num and mode == 'val':
                    break

            if count_real == val_num and mode == 'val':
                break

    

    df_name_5 = ['FFHQ']
    label = 0
    if df_name in df_name_5:
        for image in os.listdir('/home/zyn/disk1/dfdcProtocol/test/real/FFHQ'):
            celeba_hq.append('/home/zyn/disk1/dfdcProtocol/test/real/FFHQ'+'/'+image)
            celeba_hq_lables.append(label)
            count_real += 1
            if count_real == val_num and mode == 'val':  # 1488 2976
                break

    fake_path_all = celeba_hq 
    fake_labels_all = celeba_hq_lables
    return fake_path_all, fake_labels_all
    
def unseen_generator2(mode,df_name, val_num):
    count_real = 0
    celeba_hq = []
    celeba_hq_lables = []
    val_num = val_num # 1250

    df_name_1 = ['Float']  
    if df_name in df_name_1:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/CDF++_Float_face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_2 = ['AniTalker']  
    if df_name in df_name_2:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/AniTalker_face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_3 = ['EchoMimic']  # ['sd2.1', 'DiT', 'VQGAN', 'SiT'] ['REFace'] HART FLUX VAE
    if df_name in df_name_3:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/EchoMimic_Face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_4 = ['Real3DPortrait']  # ['sd2.1', 'DiT', 'VQGAN', 'SiT'] ['REFace'] HART FLUX VAE
    if df_name in df_name_4:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/Real3DPortrait_face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break

    df_name_5 = ['LivePortrait']  
    if df_name in df_name_5:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/LivePortrait_face'
        for video in os.listdir(dir_df):

            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break

    df_name_6 = ['EDTalk'] 
    if df_name in df_name_6:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/EDTalk_face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_7 = ['FSRT']  
    if df_name in df_name_7:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/FSRT_face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_8 = ['LIA'] 
    if df_name in df_name_8:
        dir_df = '/home/zyn/disk1/DeepfakeNewSplit/LIA_face'
        for video in os.listdir(dir_df):
            for img in os.listdir(dir_df + '/' + video):
                label = 1
                celeba_hq.append(dir_df + '/' + video + '/' + img)
                celeba_hq_lables.append(label)
                count_real += 1
                if count_real == val_num and mode == 'val':  # 1488 2976
                    break
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_9 = ['DiffusionAct']  
    if df_name in df_name_9:
        dir_df = '/home/zyn/disk1/FGM/FR/Diffusion/DiffusionAct/output'
        for img in os.listdir(dir_df):
            label = 1
            celeba_hq.append(dir_df + '/' + img)
            celeba_hq_lables.append(label)
            count_real += 1
            if count_real == val_num and mode == 'val':  # 1488 2976
                break
    df_name_5 = ['FFHQ']
    label = 0
    if df_name in df_name_5:
        for image in os.listdir('/home/zyn/disk1/dfdcProtocol/test/real/FFHQ'):
            celeba_hq.append('/home/zyn/disk1/dfdcProtocol/test/real/FFHQ'+'/'+image)
            celeba_hq_lables.append(label)
            count_real += 1
            if count_real == val_num and mode == 'val':  # 1488 2976
                break

    fake_path_all = celeba_hq  
    fake_labels_all = celeba_hq_lables  
    return fake_path_all, fake_labels_all




def my_dataset(dataset_images_path, imagesize):
    datasets = []
    mean = [0.4718, 0.3467, 0.3154]
    std = [0.1656, 0.1432, 0.1364]

    datasets_gaze = []

    trans = transforms.Compose([

        transforms.ToPILImage(),
        transforms.Resize((imagesize, imagesize)),
        transforms.ToTensor(),  # this also convert pixel value from [0,255] to [0,1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    transform = transforms.Compose([
        transforms.Resize((imagesize, imagesize)),
        # Aug(),
        transforms.ToTensor(),
        #transforms.Normalize(mean, std)
    ])
    for img_path in dataset_images_path:
        image = Image.open(img_path)
        image = transform(image)
        datasets.append(image.numpy())

    for img_path in dataset_images_path:
        image = cv2.imread(img_path)
        input_var = image[:, :, [2, 1, 0]]  # from BGR to RGB
        input_var = trans(input_var)  # .float()
        input_var = torch.autograd.Variable(input_var)
        datasets_gaze.append(input_var.numpy())

    return datasets, datasets_gaze


def MyDataloder(dataset_list,datasets_gaze_list, dataset_label_list, batch_size):
    dataset = TensorDataset(
        torch.tensor(dataset_list).float(),
        torch.tensor(datasets_gaze_list).float(),
        torch.tensor(dataset_label_list)
    )
    dataloader = DataLoader(
        dataset,  # The training samples.
        shuffle=True,
        batch_size=batch_size  # Trains with this batch size.
    )

    return dataloader



def test(test_all_datasets,test_all_labels):

    test_dataset,test_all_datasets_gaze = my_dataset(test_all_datasets, imagesize=256)
    print("Finished test dataset loaded! test dataset length:", len(test_dataset))

    test_dataloader = MyDataloder(test_dataset,test_all_datasets_gaze,test_all_labels, batch_size=24)
    print("Finished constructing test dataloader!")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")  # /data1/zhangyaning/FaceManipulationDetection/PhD_work1/cnn_baseline/checkpoints/diffusion_train_CrossEfficientViT__epoch44 "visual.transformer.resblocks.9.mlp.c_fc",
    lora_config = LoraConfig(
        r=8,  # 低秩矩阵的秩，控制训练的参数数量
        lora_alpha=32,  # LoRA 缩放因子
        target_modules=["visual.transformer.resblocks.11.mlp.c_fc", "visual.transformer.resblocks.10.mlp.c_fc",
                         "transformer.resblocks.11.mlp.c_fc"],
        # 选择需要应用 LoRA 的模块
        lora_dropout=0.1  # Dropout 比例
    )

    model = load_my('ViT-B/32')
    model = model.to(torch.float32)

    model = get_peft_model(model, lora_config)

    model = load_pretrained_model_v2(model,
                                     pretrain_checkpoint='/home/zyn/disk1/FaceManipulationDetection/deepfake/DFA_DFD_baseline/GazeCLIP_Github/checkpoints/GazeCLIP_loadpretrain/current_epoch1.pth')
   
    if torch.cuda.device_count() > 1:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.DataParallel(model)  # For multi-gpu
    #threshold = 0.7
    model.to(device)
    print("Finished load best weights.")
    model.eval()
    # since = time.time() nn.Sigmoid()
    m = nn.Softmax()
    Sum = 0  # Count the number of samples predicted correctly by model
    y_real_label = []  # Record  real label of test samples
    y_score = []  # Record  test samples scores predicted by model
    y_pre_label = []
    for inputs,inputs_gaze, labels in test_dataloader:
        inputs = inputs.to(device)
        inputs_gaze = inputs_gaze.to(device)
        labels = labels.to(device)
        _,output= model(inputs, inputs_gaze)

        output_score = m(output).to(device)
        # print("output_score", output_score)
        output_scores = output_score.detach().cpu().numpy()
        # print("output_scores", output_scores)
        y_scores = output_scores[:, 1]  # Get real class probabilities predicted by model
        # print("y_scores", y_scores)
        for i in y_scores:
            y_score.append(i)
        seen_probi, prediction = torch.max(output_score, 1)

        pred_label = prediction.detach().cpu().numpy()
        main_label = labels.detach().cpu().numpy()

        for i in main_label:
            y_real_label.append(i)
        for j in pred_label:
            y_pre_label.append(j)

        bool_list = list(
            map(lambda x, y: x == y, pred_label, main_label))
        Sum += sum(np.array(
            bool_list) * 1)
        #print(' Prediction Acc: ', (Sum / len(test_dataset)) * 100, '%')

    print("pred_label", len(y_real_label))
    print("main_label", len(y_pre_label))
    print(' Prediction Acc: ', (Sum / len(y_pre_label)) * 100, '%')

        # test_time = time.time() - since
        # print('Total test  complete in {:.0f}m {:.0f}s'.format(test_time // 60, test_time % 60))

    return y_real_label, y_pre_label, y_score


def test_AUC(y_real_label, y_score):
    y_test = np.array(y_real_label)
    y_pros = np.array(y_score)
    fpr, tpr, thresholds = metrics.roc_curve(y_test, y_pros, pos_label=1)
    roc_auc = auc(fpr, tpr)
    print(' AUC:%0.5f' % roc_auc)
    return roc_auc


if __name__ == '__main__':

    # df_name_list = ['LivePortrait', 'DiffusionAct', 'Float', 'LIA', 'FSRT', 'EDTalk', 'AniTalker', 'Real3DPortrait', 'FFHQ'   ]
    df_name_list = ['simswap','uniface', 'e4s', 'inswap','sd2.1', 'DiT', 'VQGAN', 'SiT','REFace','FFHQ'] #['sd2.1', 'DiT', 'VQGAN', 'SiT'] ['REFace']'REFace','simswap','uniface', 'e4s', 'inswap','sd2.1', 'DiT', 'VQGAN', 'SiT','REFace',
    
    
    val_num = 500
    test_all_datasets = []
    test_all_labels = []

    for df_name in df_name_list:
        test_datasets, test_labels = unseen_generator(mode='val', df_name=df_name, val_num=val_num)
        print(df_name, len(test_datasets))
        test_all_datasets.extend(test_datasets)
        test_all_labels.extend(test_labels)

    y_real_label, y_pre_label, y_score = test(test_all_datasets, test_all_labels)


    roc_auc = test_AUC(y_real_label, y_score)


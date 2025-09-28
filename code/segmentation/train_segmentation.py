import os
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import functional as F
import random

from segmentation.loss import CombinedLoss
from segmentation.dataloader import make_dataloaders
from segmentation.models import UNet2D

def get_args():
    parser = argparse.ArgumentParser('BrainTumor', add_help=False)
    # data params
    parser.add_argument('--data_path', type=str, default='./data')
    parser.add_argument('--input_data_type', type=str, default='float32')
    
    # model params
   
    # optimizer params
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)

    # train params
    parser.add_argument('--num_epochs', type=int, default=30)
    
    parser.add_argument('--checkpoint_path', type=str, default='./checkpoints/')
    parser.add_argument('--gen_frm_dir', type=str, default='./output/')
    parser.add_argument('--test_results_dir', type=str, default='./test_output/')
    
    parser.add_argument('--device', type=str, default='cuda:0') #
    parser.add_argument('--experiment', type=str, default='test0920') #
    parser.add_argument('--batch_size', type=int, default=8) #
    
    return parser.parse_args()

class JointTransform:
    """同时处理图像和掩码的变换"""
    def __init__(self, augment=True):
        self.augment = augment
    
    def __call__(self, image, mask):
        # 转换为PIL图像
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        if not isinstance(mask, Image.Image):
            mask = Image.fromarray(mask)
        
        # 转换为Tensor
        image = F.to_tensor(image)
        mask = F.to_tensor(mask)
        
        if self.augment: 
            # 随机水平翻转
            if random.random() > 0.5:
                image = F.hflip(image)
                mask = F.hflip(mask)
            
            # 随机垂直翻转
            if random.random() > 0.5:
                image = F.vflip(image)
                mask = F.vflip(mask)
            
            # 随机旋转 (0°, 90°, 180°, 270°)
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                image = F.rotate(image, angle)
                mask = F.rotate(mask, angle)
            
            # 随机亮度、对比度调整
            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            image = F.adjust_brightness(image, brightness)
            image = F.adjust_contrast(image, contrast)
            
            # 高斯噪声
            if random.random() < 0.3:
                noise = torch.randn_like(image) * 0.1
                image = image + noise
                image = torch.clamp(image, 0, 1)
        
        # 标准化到[-1, 1]
        image = F.normalize(image, mean=[0.5], std=[0.5])
        
        return image, mask

def get_train_transforms():
    """训练数据增强变换 - TorchVision版本"""
    return JointTransform(augment=True)

def get_val_transforms():
    """验证/测试数据变换 - TorchVision版本"""
    return JointTransform(augment=False)
    
def calculate_dice(preds, targets, threshold=0.5):
    """计算Dice系数"""
    preds_bin = (preds > threshold).float()
    targets_bin = (targets > 0.5).float()
    
    intersection = (preds_bin * targets_bin).sum()
    dice = (2. * intersection) / (preds_bin.sum() + targets_bin.sum() + 1e-8)
    
    return dice.item()

def calculate_iou(preds, targets, threshold=0.5):
    """计算IoU"""
    preds_bin = (preds > threshold).float()
    targets_bin = (targets > 0.5).float()
    
    intersection = (preds_bin * targets_bin).sum()
    union = preds_bin.sum() + targets_bin.sum() - intersection
    
    iou = intersection / (union + 1e-8)
    return iou.item()

def save_plots(data,epoch_id,batch_id, res_path, figsize=None, cmap="viridis", npy=False, **imshow_args):
    data = data.detach().cpu()
    fig = plt.figure(figsize=figsize)
    ax = plt.axes()
    ax.set_axis_off()
    img = ax.imshow(data,  cmap=cmap, **imshow_args)
    plt.savefig('{}/{}.png'.format(res_path, 'epoch'+str(epoch_id) + '_batch_id' + str(batch_id)))
    plt.close() 

def train_model(args, model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device):
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    val_dice_scores = []
    start_epoch = 0
    
    # >>> 新增: 创建 / 加载 checkpoint 逻辑 <<<
    checkpoint_dir = os.path.join(args.checkpoint_path, args.experiment)
    os.makedirs(checkpoint_dir, exist_ok=True)

    latest_ckpt = os.path.join(checkpoint_dir, f"ckpt_latest.pth") 

    if os.path.exists(latest_ckpt):
        print(f"[INFO] Found checkpoint: {latest_ckpt}, now loading...")
        checkpoint = torch.load(latest_ckpt, map_location=args.device)

        # 加载模型参数
        model.load_state_dict(checkpoint['model'])
        # 加载优化器参数
        optimizer.load_state_dict(checkpoint['optim'])

        # 恢复 epoch 及迭代数
        start_epoch = checkpoint.get('epoch', 0)
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        train_losses = checkpoint.get('train_losses', [])
        val_losses = checkpoint.get('val_losses', [])
        val_dice_scores = checkpoint.get('val_dice_scores', [])
        print(f"[INFO] Loaded checkpoint successfully! start_epoch={start_epoch}")

    else:
        print("[INFO] No existing checkpoint found, starting from scratch...")
    
    for epoch in range(start_epoch, num_epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        train_count = 0
        
        train_bar = tqdm(train_loader, total=len(train_loader), desc=f"Epoch [{epoch}/{num_epochs}]")
        val_bar = tqdm(val_loader, total=len(val_loader), desc=f"Epoch [{epoch}/{num_epochs}]")
        
        for batch_id, test_ims in enumerate(train_bar):
            images, masks = test_ims['input'], test_ims['target']
            images = images.to(device)
            masks = masks.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            train_count += 1
            
            train_bar.set_postfix({
                'train_loss': f"{loss.item():.4f}",
            })
            
            if batch_id % 10 == 0:
                with open(args.gen_frm_dir + '/log.output','a') as file:
                    print("Epoch:{},Batch:{}".format(epoch,batch_id),file=file)
                    print("train_loss:{}".format(running_loss/train_count),file=file)
                    print("----------------------------------------",file=file)
            if batch_id % 80 == 0:
                masks = masks.cpu()
                temp_plot = outputs[0]
                save_plots(images[0].squeeze(0),epoch,batch_id,os.path.join(args.gen_frm_dir, 'X'))
                save_plots(masks[0].squeeze(0),epoch,batch_id,os.path.join(args.gen_frm_dir, 'Y'))
                save_plots(temp_plot.squeeze(0),epoch,batch_id,os.path.join(args.gen_frm_dir, 'Result'))
            
            # if i % 10 == 9:  # 每10个batch打印一次
            #     print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
        
        # 计算平均训练损失
        epoch_train_loss = running_loss / len(train_loader)
        train_losses.append(epoch_train_loss)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        dice_score = 0.0
        
        with torch.no_grad():
            for images, test_ims in enumerate(val_bar):
                images, masks = test_ims['input'], test_ims['target']
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                
                # 计算Dice分数
                preds = torch.sigmoid(outputs)
                dice = calculate_dice(preds, masks)
                dice_score += dice
                
                val_bar.set_postfix({
                    'val_loss': f"{loss.item():.4f}",
                    'dice': f"{dice:.4f}",
                })
        
        epoch_val_loss = val_loss / len(val_loader)
        epoch_dice_score = dice_score / len(val_loader)
        
        val_losses.append(epoch_val_loss)
        val_dice_scores.append(epoch_dice_score)
        
        # 更新学习率
        scheduler.step(epoch_val_loss)
        
        # 保存最佳模型
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            # 存储checkpoints
            ckpt_path = os.path.join(checkpoint_dir, f"ckpt_best.pth")
            torch.save({
                'epoch': epoch,
                'train_losses': train_losses,
                'vali_losses': val_losses,
                'val_dice_scores': val_dice_scores,
                'best_loss': best_val_loss,
                'model': model.state_dict(),
                'optim': optimizer.state_dict(),
            }, ckpt_path)
            print(f"[INFO] Saved checkpoint to {ckpt_path}")
        # 存储checkpoints
        ckpt_path = os.path.join(checkpoint_dir, f"ckpt_latest.pth")
        torch.save({
            'epoch': epoch,
            'train_losses': train_losses,
            'vali_losses': val_losses,
            'val_dice_scores': val_dice_scores,
            'best_loss': best_val_loss,
            'model': model.state_dict(),
            'optim': optimizer.state_dict(),
        }, ckpt_path)
        print(f"[INFO] Saved checkpoint to {ckpt_path}")
        
        print(f'Epoch [{epoch}/{num_epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Dice: {epoch_dice_score:.4f}')
    
    return train_losses, val_losses, val_dice_scores

def evaluate_model(model, test_loader, device):
    model.eval()
    dice_scores = []
    iou_scores = []
    test_bar = tqdm(test_loader, total=len(test_loader))
    
    with torch.no_grad():
        for images, test_ims in enumerate(test_bar):
            images, masks = test_ims['input'], test_ims['target']
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = torch.sigmoid(outputs)
            
            # 计算Dice系数
            dice = calculate_dice(preds, masks)
            dice_scores.append(dice)
            
            # 计算IoU
            iou = calculate_iou(preds, masks)
            iou_scores.append(iou)
    
    return np.mean(dice_scores), np.mean(iou_scores)

def predict_single_image(model, image_path, device, transform=None):
    """预测单张图像"""
    model.eval()
    
    # 加载和预处理图像
    image = Image.open(image_path).convert('L')
    image = np.array(image)
    
    if transform:
        augmented = transform(image=image)
        image = augmented['image']
    else:
        # 如果没有变换，至少转换为张量
        image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).float()
        image = image.to(device)
    
    with torch.no_grad():
        output = model(image)
        prediction = torch.sigmoid(output)
        prediction = (prediction > 0.5).float()
        prediction = prediction.squeeze().cpu().numpy()
    
    return prediction

def visualize_results(image, mask, prediction, save_path=None):
    """可视化结果"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    axes[2].imshow(prediction, cmap='gray')
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    args.gen_frm_dir = os.path.join(args.gen_frm_dir, args.experiment)
    if os.path.exists(args.gen_frm_dir):
        import shutil
        shutil.rmtree(args.gen_frm_dir)
    os.makedirs(args.gen_frm_dir)
    
    result_dir = os.path.join(args.gen_frm_dir, 'Result')
    os.mkdir(result_dir)
    x_dir = os.path.join(args.gen_frm_dir, 'X')
    os.mkdir(x_dir)
    y_dir = os.path.join(args.gen_frm_dir, 'Y')
    os.mkdir(y_dir)

    # 数据变换
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()

    # 创建数据集和数据加载器
    [train_loader, val_loader, test_loader] = make_dataloaders(args.data_path, args.batch_size, ['train','val','test'], train_transforms, val_transforms)

    # 创建模型
    model = UNet2D(n_channels=1, n_classes=1).to(device)

    # 定义损失函数和优化器
    criterion = CombinedLoss(alpha=0.5)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # 训练模型
    train_losses, val_losses, val_dice_scores = train_model(
        args, model, train_loader, val_loader, criterion, optimizer, scheduler, 
        num_epochs=args.num_epochs, device=device
    )
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.legend()
    plt.title('Loss Curve')
    
    plt.subplot(1, 2, 2)
    plt.plot(val_dice_scores, label='Validation Dice Score')
    plt.legend()
    plt.title('Dice Score Curve')
    plt.savefig(args.gen_frm_dir + '/training_curves.png')
    plt.close()
    
    # test
    checkpoint_dir = os.path.join(args.checkpoint_path, args.experiment)
    latest_ckpt = os.path.join(checkpoint_dir, f"ckpt_best.pth")
    checkpoint = torch.load(latest_ckpt, map_location=args.device)
    model.load_state_dict(checkpoint['model'])
    
    dice_scores, iou_scores = evaluate_model(model, test_loader, device)
    
    print("test dice score = ", dice_scores)
    print("test iou score = ", iou_scores)

if __name__ == '__main__':
    args = get_args()
    main(args)
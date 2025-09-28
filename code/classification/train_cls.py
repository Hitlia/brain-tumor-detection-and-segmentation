import os
import torch
import torch.optim as optim
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import functional as F
import random

from classification.dataloader import make_dataloaders
from classification.models import CNN_BT

def get_args():
    parser = argparse.ArgumentParser('BrainTumor', add_help=False)
    # data params
    parser.add_argument('--data_path', type=str, default='./data/raw_data')
    parser.add_argument('--input_data_type', type=str, default='float32')
    
    # model params
   
    # optimizer params
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-5)

    # train params
    parser.add_argument('--num_epochs', type=int, default=30)
    
    parser.add_argument('--checkpoint_path', type=str, default='./cls_checkpoints/')
    parser.add_argument('--gen_frm_dir', type=str, default='./cls_output/')
    parser.add_argument('--test_results_dir', type=str, default='./cls_test_output/')
    
    parser.add_argument('--device', type=str, default='cuda:0') #
    parser.add_argument('--experiment', type=str, default='test0923') #
    parser.add_argument('--batch_size', type=int, default=8) #
    
    return parser.parse_args()

class JointTransform:
    """处理图像的变换"""
    def __init__(self, augment=True):
        self.augment = augment
    
    def __call__(self, image):
        # 转换为PIL图像
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        
        # 转换为Tensor
        image = F.to_tensor(image)
        
        if self.augment: 
            # 随机水平翻转
            if random.random() > 0.5:
                image = F.hflip(image)
            
            # 随机垂直翻转
            if random.random() > 0.5:
                image = F.vflip(image)
            
            # 随机旋转 (0°, 90°, 180°, 270°)
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                image = F.rotate(image, angle)
            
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
        
        return image

def get_train_transforms():
    """训练数据增强变换 - TorchVision版本"""
    return JointTransform(augment=True)

def get_val_transforms():
    """验证/测试数据变换 - TorchVision版本"""
    return JointTransform(augment=False)

def train_model(args, model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device):
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    train_accuracies = []
    accuracies = []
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
        print(f"[INFO] Loaded checkpoint successfully! start_epoch={start_epoch}")
    else:
        print("[INFO] No existing checkpoint found, starting from scratch...")
    
    for epoch in range(start_epoch, num_epochs):
        # 训练阶段
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        train_bar = tqdm(train_loader, total=len(train_loader), desc=f"Epoch [{epoch}/{num_epochs}]")
        val_bar = tqdm(val_loader, total=len(val_loader), desc=f"Epoch [{epoch}/{num_epochs}]")
        
        for batch_id, test_ims in enumerate(train_bar):
            images, labels = test_ims['input'], test_ims['target']
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels.float().view(-1, 1))
            
            # 反向传播和优化
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted.view(-1) == labels.view(-1)).sum().item()
            
            train_bar.set_postfix({
                'train_loss': f"{(loss).item():.4f}",
                'train_acc': f"{(100 * correct / total):.4f}",
            })
            
            if batch_id % 10 == 0:
                with open(args.gen_frm_dir + '/log.output','a') as file:
                    print("Epoch:{},Batch:{}".format(epoch,batch_id),file=file)
                    print("train_loss:{}".format(loss),file=file)
                    print("train_acc:{}".format(100 * correct / total),file=file)
                    print("----------------------------------------",file=file)
        
        # 计算平均训练损失
        train_acc = 100 * correct / total
        epoch_train_loss = running_loss / len(train_loader)
        train_losses.append(epoch_train_loss)
        train_accuracies.append(train_acc)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, test_ims in enumerate(val_bar):
                images, labels = test_ims['input'], test_ims['target']
                images = images.to(device)
                labels = labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels.float().view(-1, 1))
                val_loss += loss.item()
                
                predicted = (outputs > 0.5).float()
                val_total += labels.size(0)
                val_correct += (predicted.view(-1) == labels.view(-1)).sum().item()
                
                val_bar.set_postfix({
                    'val_loss': f"{loss.item():.4f}",
                    'val_acc': f"{(100 * val_correct / val_total):.4f}",
                })
        
        epoch_val_loss = val_loss / len(val_loader)        
        val_losses.append(epoch_val_loss)
        val_acc = 100 * val_correct / val_total
        accuracies.append(val_acc)
        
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
            'best_loss': best_val_loss,
            'model': model.state_dict(),
            'optim': optimizer.state_dict(),
        }, ckpt_path)
        print(f"[INFO] Saved checkpoint to {ckpt_path}")
        
        print(f'Epoch [{epoch}/{num_epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Accuracy: {val_acc:.4f}')
    
    return train_losses, train_accuracies, val_losses, accuracies

def evaluate_model(model, test_loader, device):
    model.eval()
    test_correct = 0
    test_total = 0
    
    test_bar = tqdm(test_loader, total=len(test_loader))
    with torch.no_grad():
        for images, test_ims in enumerate(test_bar):
            images, labels = test_ims['input'], test_ims['target']
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            
            predicted = (outputs > 0.5).float()
            test_total += labels.size(0)
            test_correct += (predicted.view(-1) == labels.view(-1)).sum().item()
            
            test_bar.set_postfix({
                'test_acc': f"{(100 * test_correct / test_total):.4f}",
            })
        
    test_acc = 100 * test_correct / test_total
    
    return test_acc


def predict(model, pred_loader, device):
    model.eval()
    predictions = []
    probabilities = []
    pred_bar = tqdm(pred_loader, total=len(pred_loader))
    
    with torch.no_grad():
        for images, test_ims in enumerate(pred_bar):
            images = test_ims['input']
            images = images.to(device)
            
            outputs = model(images)
            prob = outputs.cpu().numpy()
            pred = (outputs > 0.5).float().cpu().numpy()
            
            predictions.extend(pred)
            probabilities.extend(prob)
            
    return predictions, probabilities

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
        prob = output.cpu().numpy()
        pred = (output > 0.5).float().cpu().numpy()
    
    return pred, prob

def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    args.gen_frm_dir = os.path.join(args.gen_frm_dir, args.experiment)
    if os.path.exists(args.gen_frm_dir):
        import shutil
        shutil.rmtree(args.gen_frm_dir)
    os.makedirs(args.gen_frm_dir)

    # 数据变换
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()

    # 创建数据集和数据加载器
    [train_loader, val_loader, test_loader] = make_dataloaders(args.data_path, args.batch_size, ['train','val','test'], train_transforms, val_transforms)

    # 创建模型
    model = CNN_BT(in_channels=1, num_classes=1).to(device)

    # 定义损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # 训练模型
    train_losses, train_accs, val_losses, val_accs = train_model(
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
    plt.plot(train_accs, label='Training Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy Curve')
    plt.savefig(args.gen_frm_dir + '/training_curves.png')
    plt.close()
    
    # test
    checkpoint_dir = os.path.join(args.checkpoint_path, args.experiment)
    latest_ckpt = os.path.join(checkpoint_dir, f"ckpt_best.pth")
    checkpoint = torch.load(latest_ckpt, map_location=args.device)
    model.load_state_dict(checkpoint['model'])
    
    test_acc = evaluate_model(model, test_loader, device)
    
    print("test accuracy = ", test_acc)

if __name__ == '__main__':
    args = get_args()
    main(args)
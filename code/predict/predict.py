import os
import torch
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision.transforms import functional as F
import cv2
import matplotlib.pyplot as plt

from predict.dataloader import make_dataloaders
from classification.models import CNN_BT
from segmentation.models import UNet2D

def get_args():
    parser = argparse.ArgumentParser('BrainTumor', add_help=False)
    # data params 
    parser.add_argument('--data_path', type=str, default='./data/raw_data')
    parser.add_argument('--input_data_type', type=str, default='float32')
    
    parser.add_argument('--cls_checkpoint_path', type=str, default='./cls_checkpoints/test0923/')
    parser.add_argument('--seg_checkpoint_path', type=str, default='./checkpoints/test0919/')
    parser.add_argument('--gen_frm_dir', type=str, default='./pred_output/')
    
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--experiment', type=str, default='predict0923')
    parser.add_argument('--batch_size', type=int, default=1)
    
    # 新增参数
    parser.add_argument('--seg_threshold_high', type=float, default=0.8, help='高分割阈值')
    parser.add_argument('--seg_threshold_low', type=float, default=0.2, help='低分割阈值')
    parser.add_argument('--seg_threshold_medium', type=float, default=0.5, help='分割阈值')
    parser.add_argument('--cls_threshold', type=float, default=0.5, help='分类阈值')
    
    return parser.parse_args()

class JointTransform:
    """处理图像的变换"""
    def __init__(self, augment=True):
        self.augment = augment
    
    def __call__(self, image):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image) 
        image = F.to_tensor(image) 
        image = F.normalize(image, mean=[0.5], std=[0.5])
        return image

class ResultVisualizer:
    """结果可视化类"""
    def __init__(self, output_dir, seg_threshold_high=0.8, seg_threshold_low=0.2, seg_threshold_medium=0.5, cls_threshold=0.5):
        self.output_dir = output_dir
        self.seg_threshold_high = seg_threshold_high
        self.seg_threshold_low = seg_threshold_low
        self.seg_threshold_medium = seg_threshold_medium
        self.cls_threshold = cls_threshold
        os.makedirs(output_dir, exist_ok=True)
    
    def _prepare_segmentation_mask(self, seg_array, target_shape):
        """准备分割掩码"""
        # 转换为0-255范围
        seg_mask = (seg_array * 255).astype(np.uint8)
        # 调整到原始图像大小
        seg_mask = cv2.resize(seg_mask, target_shape)
        # 二值化
        _, binary_mask = cv2.threshold(seg_mask, 127, 255, cv2.THRESH_BINARY)
        return binary_mask
    
    def _add_text_to_image(self, image, text, position, font_scale, color=255, thickness=1):
        """添加文本到图像"""
        return cv2.putText(
            image, text, position, 
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
            color, thickness, cv2.LINE_AA
        )
    
    def _calculate_font_scale(self, image_shape):
        """根据图像大小计算合适的字体大小"""
        height, width = image_shape
        return height / (height + width)  # 调整系数以获得更好的视觉效果
    
    def _create_comparison_image(self, original_img, processed_img, text):
        """创建对比图像"""
        # 确保两张图像大小相同
        if original_img.shape != processed_img.shape:
            processed_img = cv2.resize(processed_img, (original_img.shape[1], original_img.shape[0]))
        
        # 水平拼接
        comparison = np.hstack([original_img, processed_img])
        return comparison
    
    def _determine_case(self, cls_pred, seg_max_value):
        """确定当前案例类型"""
        if cls_pred and seg_max_value > self.seg_threshold_medium or seg_max_value > self.seg_threshold_high:
            return "tumor_detected"
        elif not cls_pred and seg_max_value < self.seg_threshold_medium or seg_max_value < self.seg_threshold_low:
            return "no_tumor"
        else:
            return "uncertain"
    
    def visualize_result(self, image, pred_seg, cls_pred, original_file_path, file_name, original_shape):
        """
        可视化预测结果
        
        参数:
            image: 模型输入图像 (Tensor)
            pred_seg: 分割预测结果 (Tensor)
            cls_pred: 分类预测结果 (numpy array)
            original_file_path: 原始图像文件路径
            file_name: 文件名
            original_shape: 原始图像形状 (rows, cols)
        """
        # 转换为numpy数组
        image_np = image.detach().cpu().numpy().squeeze()
        seg_np = pred_seg.detach().cpu().numpy().squeeze()
        cls_pred = cls_pred.squeeze()
        
        # 获取原始图像
        original_img = cv2.imread(original_file_path, cv2.IMREAD_GRAYSCALE)
        if original_img is None:
            print(f"警告: 无法读取原始图像 {original_file_path}")
            return
        
        rows, cols = original_shape
        target_shape = (int(cols), int(rows))  # OpenCV使用 (width, height)
        
        # 确定案例类型
        seg_max_value = np.max(seg_np)
        case_type = self._determine_case(cls_pred > self.cls_threshold, seg_max_value)
        
        # 计算字体大小
        font_scale = self._calculate_font_scale(original_img.shape)
        text_position = (int(rows/20), int(cols/15))
        
        if case_type == "tumor_detected":
            # 肿瘤检测到的情况
            binary_mask = self._prepare_segmentation_mask(seg_np, target_shape)
            
            # 创建叠加图像
            overlay = cv2.addWeighted(original_img, 0.9, binary_mask, 1, 0)
            overlay = self._add_text_to_image(overlay, 'Tumor detected', text_position, font_scale)
            
            # 创建对比图像
            result_img = self._create_comparison_image(original_img, overlay, 'Tumor Detection')
            
        elif case_type == "no_tumor":
            # 未检测到肿瘤的情况
            no_tumor_img = self._add_text_to_image(original_img.copy(), 'No tumor detected', text_position, font_scale)
            result_img = self._create_comparison_image(original_img, no_tumor_img, 'No Tumor')
            
        else:
            # 不确定的情况
            binary_mask = self._prepare_segmentation_mask(seg_np, target_shape)
            overlay = cv2.addWeighted(original_img, 0.9, binary_mask, 1, 0)
            overlay = self._add_text_to_image(overlay, 'No decision', text_position, font_scale)
            result_img = self._create_comparison_image(original_img, overlay, 'Uncertain')
        
        # 保存结果
        output_path = os.path.join(self.output_dir, f"{file_name.split('.')[0]}.png")
        cv2.imwrite(output_path, result_img)
        
        return case_type

def predict(model_cls, model_seg, pred_loader, device, visualizer, args):
    """预测函数"""
    model_cls.eval()
    model_seg.eval()
    
    predictions = []
    probabilities = []
    seg_results = []
    case_statistics = {"tumor_detected": 0, "no_tumor": 0, "uncertain": 0}
    
    pred_bar = tqdm(pred_loader, total=len(pred_loader), desc="Predicting")
    
    with torch.no_grad():
        for batch in pred_bar:
            # 获取数据
            images = batch['input'].to(device)
            file_names = batch['file_name']
            original_shapes = batch['rows'], batch['cols']
            
            # 分类预测
            cls_outputs = model_cls(images)
            cls_probs = cls_outputs.cpu().numpy()
            cls_preds = (cls_outputs > args.cls_threshold).float().cpu().numpy()
            
            # 分割预测
            seg_outputs = model_seg(images)
            seg_probs = torch.sigmoid(seg_outputs)
            
            # 存储结果
            predictions.extend(cls_preds)
            probabilities.extend(cls_probs)
            seg_results.append(seg_probs.cpu())
            
            # 可视化每个样本
            for i in range(images.size(0)):
                original_file_path = os.path.join("./data/raw_data", "pred", file_names[i])
                
                case_type = visualizer.visualize_result(
                    image=images[i].unsqueeze(0),
                    pred_seg=seg_probs[i].unsqueeze(0),
                    cls_pred=cls_preds[i],
                    original_file_path=original_file_path,
                    file_name=file_names[i],
                    original_shape=(original_shapes[0][i], original_shapes[1][i])
                )
                
                if case_type:
                    case_statistics[case_type] += 1
            
            # 更新进度条信息
            pred_bar.set_postfix({
                'Tumor': case_statistics['tumor_detected'],
                'NoTumor': case_statistics['no_tumor'],
                'Uncertain': case_statistics['uncertain']
            })
    
    # 合并分割结果
    seg_results = torch.cat(seg_results, dim=0).numpy()
    
    # 打印统计信息
    total_cases = sum(case_statistics.values())
    print("\n预测结果统计:")
    for case_type, count in case_statistics.items():
        percentage = (count / total_cases) * 100
        print(f"{case_type}: {count} ({percentage:.1f}%)")
    
    return predictions, probabilities, seg_results, case_statistics

def save_results(predictions, probabilities, seg_results, case_stats, output_dir):
    """保存预测结果"""
    np.save(os.path.join(output_dir, "predictions.npy"), np.array(predictions))
    np.save(os.path.join(output_dir, "probabilities.npy"), np.array(probabilities))
    np.save(os.path.join(output_dir, "segmentation_results.npy"), seg_results)
    
    # 保存统计信息
    with open(os.path.join(output_dir, "statistics.txt"), "w") as f:
        f.write("预测结果统计:\n")
        total = sum(case_stats.values())
        for case_type, count in case_stats.items():
            percentage = (count / total) * 100
            f.write(f"{case_type}: {count} ({percentage:.1f}%)\n")

def main(args):
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建输出目录
    output_dir = os.path.join(args.gen_frm_dir, args.experiment)
    if os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    
    result_dir = os.path.join(output_dir, 'Result')
    os.makedirs(result_dir, exist_ok=True)
    
    # 创建可视化器
    visualizer = ResultVisualizer(
        output_dir=result_dir,
        seg_threshold_high=args.seg_threshold_high,
        seg_threshold_low=args.seg_threshold_low,
        seg_threshold_medium=args.seg_threshold_medium,
        cls_threshold=args.cls_threshold
    )
    
    # 数据变换
    pred_transforms = JointTransform(augment=False)
    
    # 创建数据加载器
    pred_loader = make_dataloaders(args.data_path, args.batch_size, pred_transforms)
    
    # 创建模型
    model_cls = CNN_BT(in_channels=1, num_classes=1).to(device)
    model_seg = UNet2D(n_channels=1, n_classes=1).to(device)
    
    # 加载检查点
    cls_ckpt = os.path.join(args.cls_checkpoint_path, "ckpt_best.pth")
    seg_ckpt = os.path.join(args.seg_checkpoint_path, "ckpt_latest.pth")
    
    if os.path.exists(cls_ckpt):
        print(f"[INFO] 加载分类模型: {cls_ckpt}")
        checkpoint = torch.load(cls_ckpt, map_location=device)
        model_cls.load_state_dict(checkpoint['model'])
    else:
        print(f"[ERROR] 分类模型检查点不存在: {cls_ckpt}")
        return
    
    if os.path.exists(seg_ckpt):
        print(f"[INFO] 加载分割模型: {seg_ckpt}")
        checkpoint = torch.load(seg_ckpt, map_location=device)
        model_seg.load_state_dict(checkpoint['model'])
    else:
        print(f"[ERROR] 分割模型检查点不存在: {seg_ckpt}")
        return
    
    # 执行预测
    predictions, probabilities, seg_results, case_stats = predict(
        model_cls, model_seg, pred_loader, device, visualizer, args
    )
    
    # 保存结果
    save_results(predictions, probabilities, seg_results, case_stats, output_dir)
    
    print(f"\n预测完成! 结果保存在: {output_dir}")

if __name__ == '__main__':
    args = get_args()
    main(args)
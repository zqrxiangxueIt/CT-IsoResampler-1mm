import SimpleITK as sitk
import os
import glob
from tqdm import tqdm  # 进度条


def resample_image_to_isotropic(image, new_spacing=[1.0, 1.0, 1.0], default_value=-50.0, is_label=False):
    """
    重采样到各向同性分辨率 (1x1x1 mm)
    """
    original_size = image.GetSize()
    original_spacing = image.GetSpacing()
    original_direction = image.GetDirection()
    original_origin = image.GetOrigin()

    # 计算新尺寸
    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(original_size, original_spacing, new_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(original_direction)
    resampler.SetOutputOrigin(original_origin)
    resampler.SetTransform(sitk.Transform())

    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
    else:
        # 图像使用 B-Spline
        resampler.SetInterpolator(sitk.sitkBSpline)
        # 【关键修改】背景填充值设为 -50，与你上一阶段的处理保持一致
        resampler.SetDefaultPixelValue(default_value)

    return resampler.Execute(image)


def run_resampling():
    # 1. 输入路径 (上一阶段处理好的数据)
    input_root = r"E:\MedicalData_Preprocessed_limit_HU"

    # 2. 输出路径 (新数据集)
    output_root = r"E:\MedicalData_Resampled_1mm"

    # 递归搜索所有 .nii.gz
    # 注意：这里我们只搜图像。如果你有标签，需要写额外的逻辑来配对。
    image_paths = sorted(glob.glob(os.path.join(input_root, "**", "*.nii.gz"), recursive=True))

    print(f"准备重采样 {len(image_paths)} 个文件到 1x1x1 mm...")

    for img_path in tqdm(image_paths):
        try:
            # 读取
            itk_img = sitk.ReadImage(img_path)

            # 重采样 (注意 default_value=-50)
            resampled_img = resample_image_to_isotropic(itk_img, is_label=False, default_value=-50.0)

            # --- 保持目录结构保存 ---
            # 计算相对路径
            relative_path = os.path.relpath(img_path, input_root)
            # 拼接新路径
            output_path = os.path.join(output_root, relative_path)
            # 创建文件夹
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            # 保存
            sitk.WriteImage(resampled_img, output_path)

        except Exception as e:
            print(f"\n处理失败: {img_path}")
            print(f"错误信息: {e}")


if __name__ == "__main__":
    run_resampling()
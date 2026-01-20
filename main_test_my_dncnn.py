import os.path
import logging
import argparse
import numpy as np
from collections import OrderedDict
import torch

from utils import utils_logger
from utils import utils_model
from utils import utils_image as util


"""
用于测试自己训练的 DnCNN 模型
- 支持配对的噪声图像(L)和干净图像(H)
- 计算 PSNR 和 SSIM 指标
"""


def main():
    # ----------------------------------------
    # 参数设置 - 根据你的情况修改这里
    # ----------------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, 
                        default='denoising/dncnn25/models/10000_G.pth',  # ← 修改为你的模型路径
                        help='path of trained model')
    parser.add_argument('--testset_L', type=str, 
                        default='testsets/EBimagesL',  # ← 噪声图像文件夹
                        help='path of noisy test images')
    parser.add_argument('--testset_H', type=str, 
                        default='testsets/EBimagesH',  # ← 干净图像文件夹
                        help='path of clean test images (ground truth)')
    parser.add_argument('--results', type=str, 
                        default='results/my_dncnn_test',  # ← 结果保存路径
                        help='path to save results')
    parser.add_argument('--n_channels', type=int, default=1, 
                        help='1 for grayscale, 3 for color')
    parser.add_argument('--nb', type=int, default=17, 
                        help='number of conv layers, 17 for dncnn')
    parser.add_argument('--x8', type=bool, default=False, 
                        help='x8 to boost performance')
    parser.add_argument('--show_img', type=bool, default=False, 
                        help='show the image')
    args = parser.parse_args()

    # ----------------------------------------
    # 路径设置
    # ----------------------------------------
    L_path = args.testset_L  # 噪声图像路径
    H_path = args.testset_H  # 干净图像路径（真值）
    E_path = args.results    # 结果保存路径
    util.mkdir(E_path)

    # ----------------------------------------
    # 日志设置
    # ----------------------------------------
    logger_name = 'test_results'
    utils_logger.logger_info(logger_name, log_path=os.path.join(E_path, logger_name + '.log'))
    logger = logging.getLogger(logger_name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info('Using device: {}'.format(device))

    # ----------------------------------------
    # 加载模型
    # ----------------------------------------
    from models.network_dncnn import DnCNN as net
    model = net(in_nc=args.n_channels, out_nc=args.n_channels, nc=64, nb=args.nb, act_mode='BR')
    model.load_state_dict(torch.load(args.model_path), strict=True)
    model.eval()
    for k, v in model.named_parameters():
        v.requires_grad = False
    model = model.to(device)

    logger.info('Model path: {:s}'.format(args.model_path))
    number_parameters = sum(map(lambda x: x.numel(), model.parameters()))
    logger.info('Params number: {}'.format(number_parameters))

    # ----------------------------------------
    # 获取图像路径
    # ----------------------------------------
    L_paths = util.get_image_paths(L_path)
    H_paths = util.get_image_paths(H_path)

    assert len(L_paths) == len(H_paths), \
        'L/H mismatch - {}, {}.'.format(len(L_paths), len(H_paths))

    logger.info('Number of test images: {}'.format(len(L_paths)))
    logger.info('Noisy images path: {}'.format(L_path))
    logger.info('Clean images path: {}'.format(H_path))
    logger.info('-' * 60)

    # ----------------------------------------
    # 测试结果存储
    # ----------------------------------------
    test_results = OrderedDict()
    test_results['psnr'] = []
    test_results['ssim'] = []

    # ----------------------------------------
    # 开始测试
    # ----------------------------------------
    for idx, (img_L_path, img_H_path) in enumerate(zip(L_paths, H_paths)):

        img_name, ext = os.path.splitext(os.path.basename(img_L_path))

        # ------------------------------------
        # (1) 读取噪声图像
        # ------------------------------------
        img_L = util.imread_uint(img_L_path, n_channels=args.n_channels)
        img_L = util.uint2single(img_L)
        img_L = util.single2tensor4(img_L)
        img_L = img_L.to(device)

        # ------------------------------------
        # (2) 模型推理 - 去噪
        # ------------------------------------
        if not args.x8:
            img_E = model(img_L)
        else:
            img_E = utils_model.test_mode(model, img_L, mode=3)

        img_E = util.tensor2uint(img_E)

        # ------------------------------------
        # (3) 读取干净图像（真值）
        # ------------------------------------
        img_H = util.imread_uint(img_H_path, n_channels=args.n_channels)
        img_H = img_H.squeeze()

        # ------------------------------------
        # (4) 计算 PSNR 和 SSIM
        # ------------------------------------
        psnr = util.calculate_psnr(img_E, img_H, border=0)
        ssim = util.calculate_ssim(img_E, img_H, border=0)
        test_results['psnr'].append(psnr)
        test_results['ssim'].append(ssim)

        logger.info('{:->4d} {:>20s} | PSNR: {:>6.2f} dB | SSIM: {:.4f}'.format(
            idx + 1, img_name + ext, psnr, ssim))

        # ------------------------------------
        # (5) 保存去噪后的图像
        # ------------------------------------
        util.imsave(img_E, os.path.join(E_path, img_name + '_denoised' + ext))

    # ----------------------------------------
    # 输出平均指标
    # ----------------------------------------
    ave_psnr = sum(test_results['psnr']) / len(test_results['psnr'])
    ave_ssim = sum(test_results['ssim']) / len(test_results['ssim'])

    logger.info('-' * 60)
    logger.info('Average PSNR: {:.2f} dB'.format(ave_psnr))
    logger.info('Average SSIM: {:.4f}'.format(ave_ssim))
    logger.info('-' * 60)
    logger.info('Results saved to: {}'.format(E_path))


if __name__ == '__main__':
    main()
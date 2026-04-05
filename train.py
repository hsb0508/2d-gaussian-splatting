#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import torch
from random import randint
import numpy as np
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from plyfile import PlyData
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def _compose_with_mask(rgb, alpha_mask, background_rgb):
    if alpha_mask is None:
        return rgb
    if alpha_mask.dim() == 2:
        alpha_mask = alpha_mask.unsqueeze(0)
    alpha_mask = alpha_mask.to(device=rgb.device, dtype=rgb.dtype)
    bg = background_rgb[:, None, None].to(device=rgb.device, dtype=rgb.dtype)
    return alpha_mask * rgb + (1.0 - alpha_mask) * bg

def _masked_depth_tv(depth_map, alpha_mask):
    if alpha_mask is None:
        return depth_map.new_tensor(0.0)
    if alpha_mask.dim() == 2:
        alpha_mask = alpha_mask.unsqueeze(0)
    alpha_mask = alpha_mask.to(device=depth_map.device, dtype=depth_map.dtype).clamp(0.0, 1.0)
    dx = torch.abs(depth_map[:, :, 1:] - depth_map[:, :, :-1])
    dy = torch.abs(depth_map[:, 1:, :] - depth_map[:, :-1, :])
    mx = alpha_mask[:, :, 1:] * alpha_mask[:, :, :-1]
    my = alpha_mask[:, 1:, :] * alpha_mask[:, :-1, :]
    loss_x = (dx * mx).sum() / (mx.sum() + 1e-6)
    loss_y = (dy * my).sum() / (my.sum() + 1e-6)
    return loss_x + loss_y

def _depth_l1_loss(pred_depth, gt_depth, alpha_mask=None, depth_min=0.0, depth_max=0.0):
    valid = torch.isfinite(gt_depth) & torch.isfinite(pred_depth)
    valid = valid & (gt_depth > 0.0)
    if depth_min > 0.0:
        valid = valid & (gt_depth >= depth_min)
    if depth_max > 0.0:
        valid = valid & (gt_depth <= depth_max)
    if alpha_mask is not None:
        if alpha_mask.dim() == 2:
            alpha_mask = alpha_mask.unsqueeze(0)
        valid = valid & (alpha_mask > 0.5)
    if valid.any():
        return torch.abs(pred_depth[valid] - gt_depth[valid]).mean()
    return pred_depth.new_tensor(0.0)

def _load_anchor_points(anchor_ply_path, max_points):
    if not anchor_ply_path:
        return None
    if not os.path.exists(anchor_ply_path):
        print(f"[WARN] Chamfer anchor ply not found: {anchor_ply_path}")
        return None
    plydata = PlyData.read(anchor_ply_path)
    vertex = plydata["vertex"]
    xyz = np.stack(
        [np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])],
        axis=1,
    ).astype(np.float32)
    if max_points > 0 and xyz.shape[0] > max_points:
        ids = np.random.choice(xyz.shape[0], size=max_points, replace=False)
        xyz = xyz[ids]
    print(f"[INFO] Loaded chamfer anchor points: {xyz.shape[0]} from {anchor_ply_path}")
    return torch.from_numpy(xyz).cuda()

def _sampled_chamfer(xyz_a, xyz_b, sample_a, sample_b):
    if xyz_a.shape[0] == 0 or xyz_b.shape[0] == 0:
        return xyz_a.new_tensor(0.0)
    if sample_a > 0 and xyz_a.shape[0] > sample_a:
        ids_a = torch.randint(0, xyz_a.shape[0], (sample_a,), device=xyz_a.device)
        xyz_a = xyz_a[ids_a]
    if sample_b > 0 and xyz_b.shape[0] > sample_b:
        ids_b = torch.randint(0, xyz_b.shape[0], (sample_b,), device=xyz_b.device)
        xyz_b = xyz_b[ids_b]
    d = torch.cdist(xyz_a, xyz_b, p=2)
    return d.min(dim=1).values.mean() + d.min(dim=0).values.mean()

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    chamfer_anchor = None
    if opt.lambda_chamfer > 0:
        anchor_ply = opt.chamfer_anchor_ply
        if not anchor_ply and opt.chamfer_auto_from_source:
            candidates = [
                os.path.join(dataset.source_path, "points3d.ply"),
                os.path.join(dataset.source_path, "sparse/0/points3D.ply"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    anchor_ply = c
                    break
        chamfer_anchor = _load_anchor_points(anchor_ply, opt.chamfer_anchor_max_points)
        if chamfer_anchor is None:
            print("[WARN] Chamfer enabled but no valid anchor point cloud; chamfer loss will be skipped.")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_dist_for_log = 0.0
    ema_normal_for_log = 0.0
    ema_alpha_for_log = 0.0
    ema_chamfer_for_log = 0.0
    ema_depth_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        gt_image = viewpoint_cam.original_image.cuda()
        gt_alpha_mask = viewpoint_cam.gt_alpha_mask.cuda() if viewpoint_cam.gt_alpha_mask is not None else None
        image_loss = _compose_with_mask(image, gt_alpha_mask, background)
        gt_loss = _compose_with_mask(gt_image, gt_alpha_mask, background)
        Ll1 = l1_loss(image_loss, gt_loss)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image_loss, gt_loss))

        alpha_loss = image.new_tensor(0.0)
        if gt_alpha_mask is not None and "rend_alpha" in render_pkg:
            pred_alpha = torch.clamp(render_pkg["rend_alpha"], 0.0, 1.0)
            alpha_l1 = torch.abs(pred_alpha - gt_alpha_mask).mean()
            alpha_bg = (pred_alpha * (1.0 - gt_alpha_mask)).mean()
            alpha_fg = ((1.0 - pred_alpha) * gt_alpha_mask).mean()
            alpha_loss = (
                opt.lambda_alpha_l1 * alpha_l1
                + opt.lambda_alpha_bg * alpha_bg
                + opt.lambda_alpha_fg * alpha_fg
            )

        depth_smooth_loss = image.new_tensor(0.0)
        if opt.lambda_depth_smooth > 0 and "surf_depth" in render_pkg and gt_alpha_mask is not None:
            depth_smooth_loss = opt.lambda_depth_smooth * _masked_depth_tv(render_pkg["surf_depth"], gt_alpha_mask)

        depth_loss = image.new_tensor(0.0)
        if opt.lambda_depth > 0 and "surf_depth" in render_pkg and viewpoint_cam.gt_depth is not None:
            gt_depth = viewpoint_cam.gt_depth.cuda()
            if gt_depth.dim() == 2:
                gt_depth = gt_depth.unsqueeze(0)
            depth_loss = opt.lambda_depth * _depth_l1_loss(
                render_pkg["surf_depth"],
                gt_depth,
                gt_alpha_mask,
                opt.depth_min,
                opt.depth_max,
            )

        opacity_sparse_loss = image.new_tensor(0.0)
        if opt.lambda_opacity_sparse > 0:
            opacity_sparse_loss = opt.lambda_opacity_sparse * gaussians.get_opacity.mean()

        chamfer_loss = image.new_tensor(0.0)
        if (
            opt.lambda_chamfer > 0
            and chamfer_anchor is not None
            and iteration % max(1, opt.chamfer_interval) == 0
        ):
            chamfer_val = _sampled_chamfer(
                gaussians.get_xyz,
                chamfer_anchor,
                opt.chamfer_sample_gaussians,
                opt.chamfer_sample_anchors,
            )
            chamfer_loss = opt.lambda_chamfer * chamfer_val
        
        # regularization
        lambda_normal = opt.lambda_normal if iteration > 7000 else 0.0
        lambda_dist = opt.lambda_dist if iteration > 3000 else 0.0

        rend_dist = render_pkg["rend_dist"]
        rend_normal  = render_pkg['rend_normal']
        surf_normal = render_pkg['surf_normal']
        normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
        normal_loss = lambda_normal * (normal_error).mean()
        dist_loss = lambda_dist * (rend_dist).mean()

        # loss
        total_loss = (
            loss
            + dist_loss
            + normal_loss
            + alpha_loss
            + depth_smooth_loss
            + depth_loss
            + opacity_sparse_loss
            + chamfer_loss
        )
        
        total_loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_dist_for_log = 0.4 * dist_loss.item() + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
            ema_alpha_for_log = 0.4 * alpha_loss.item() + 0.6 * ema_alpha_for_log
            ema_chamfer_for_log = 0.4 * chamfer_loss.item() + 0.6 * ema_chamfer_for_log
            ema_depth_for_log = 0.4 * depth_loss.item() + 0.6 * ema_depth_for_log


            if iteration % 10 == 0:
                loss_dict = {
                    "Loss": f"{ema_loss_for_log:.{5}f}",
                    "distort": f"{ema_dist_for_log:.{5}f}",
                    "normal": f"{ema_normal_for_log:.{5}f}",
                    "alpha": f"{ema_alpha_for_log:.{5}f}",
                    "depth": f"{ema_depth_for_log:.{5}f}",
                    "chamfer": f"{ema_chamfer_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                }
                progress_bar.set_postfix(loss_dict)

                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            if tb_writer is not None:
                tb_writer.add_scalar('train_loss_patches/dist_loss', ema_dist_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/normal_loss', ema_normal_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/alpha_loss', ema_alpha_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/depth_loss', ema_depth_for_log, iteration)
                tb_writer.add_scalar('train_loss_patches/chamfer_loss', ema_chamfer_for_log, iteration)

            training_report(tb_writer, iteration, Ll1, total_loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background))
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)


            # Densification
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

        with torch.no_grad():        
            if network_gui.conn == None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, do_training, keep_alive, scaling_modifer, render_mode = network_gui.receive()
                    if custom_cam != None:
                        render_pkg = render(custom_cam, gaussians, pipe, background, scaling_modifer)   
                        net_image = render_net_image(render_pkg, dataset.render_items, render_mode, custom_cam)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log
                        # Add more metrics as needed
                    }
                    # Send the data
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                        break
                except Exception as e:
                    # raise e
                    network_gui.conn = None

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

@torch.no_grad()
def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/reg_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0).to("cuda")
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        from utils.general_utils import colormap
                        depth = render_pkg["surf_depth"]
                        norm = depth.max()
                        depth = depth / norm
                        depth = colormap(depth.cpu().numpy()[0], cmap='turbo')
                        tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth[None], global_step=iteration)
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)

                        try:
                            rend_alpha = render_pkg['rend_alpha']
                            rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                            surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                            tb_writer.add_images(config['name'] + "_view_{}/rend_normal".format(viewpoint.image_name), rend_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/rend_alpha".format(viewpoint.image_name), rend_alpha[None], global_step=iteration)

                            rend_dist = render_pkg["rend_dist"]
                            rend_dist = colormap(rend_dist.cpu().numpy()[0])
                            tb_writer.add_images(config['name'] + "_view_{}/rend_dist".format(viewpoint.image_name), rend_dist[None], global_step=iteration)
                        except:
                            pass

                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)

                    gt_alpha_mask = viewpoint.gt_alpha_mask.to("cuda") if viewpoint.gt_alpha_mask is not None else None
                    image_eval = _compose_with_mask(image, gt_alpha_mask, renderArgs[1])
                    gt_eval = _compose_with_mask(gt_image, gt_alpha_mask, renderArgs[1])
                    l1_test += l1_loss(image_eval, gt_eval).mean().double()
                    psnr_test += psnr(image_eval, gt_eval).mean().double()

                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint)

    # All done
    print("\nTraining complete.")

import glob
import os
import sys
from argparse import ArgumentParser
from datetime import datetime
import pickle
import itertools
import numpy as np
import torch
import torch.utils.data as Data
from natsort import natsorted
from loss.loss import CRLoss,CRLoss_blind,MINDLoss3D,CRLoss_MLPPro,CRLoss_MLPPro_Blind,CRLoss_MLPPro_Blind_Modal
from model.model import AutoEncoder
from model.utils import generate_grid, Predict_dataset, transform_unit_flow_to_flow_cuda, generate_grid_unit
from model.lapirn_model import Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl1, \
    Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl2, Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl3, \
    SpatialTransform_unit, SpatialTransformNearest_unit, smoothloss, \
    neg_Jdet_loss, NCC, multi_resolution_NCC


class LUMIR_Multimodal_Dataset(Data.Dataset):
    def __init__(self, paths_T1, paths_T2, is_train=True):
        self.paths_T1 = paths_T1
        self.paths_T2 = paths_T2
        self.is_train = is_train

    def __len__(self):
        return len(self.paths_T1) * len(self.paths_T2)

    def __getitem__(self, index):
        x_index = index // len(self.paths_T2)
        y_index = index % len(self.paths_T2)

        with open(self.paths_T1[x_index], 'rb') as f:
            x, x_seg = pickle.load(f)
        with open(self.paths_T2[y_index], 'rb') as f:
            y, y_seg = pickle.load(f)

        x, y = x[None, ...], y[None, ...]
        x = np.ascontiguousarray(x)
        y = np.ascontiguousarray(y)

        return torch.from_numpy(x).float(), torch.from_numpy(y).float()



parser = ArgumentParser()
parser.add_argument("--lr", type=float, dest="lr", default=1e-4)
parser.add_argument("--iteration_lvl1", type=int, dest="iteration_lvl1", default=3001)
parser.add_argument("--iteration_lvl2", type=int, dest="iteration_lvl2", default=3001)
parser.add_argument("--iteration_lvl3", type=int, dest="iteration_lvl3", default=3001)
parser.add_argument("--antifold", type=float, dest="antifold", default=50)
parser.add_argument("--checkpoint", type=int, dest="checkpoint", default=1000)
parser.add_argument("--start_channel", type=int, dest="start_channel", default=7)
parser.add_argument("--freeze_step", type=int, dest="freeze_step", default=3000)
opt = parser.parse_args()


model_name = "LUMIR_CRLoss_Cascade_"


datapath_T1 = 'Traindata/Heart_data/ct/'
datapath_T2 = 'Traindata/Heart_data/mr/'
names_T1 = natsorted(glob.glob(datapath_T1 + '*.pkl'))
names_T2 = natsorted(glob.glob(datapath_T2 + '*.pkl'))
assert len(names_T1) > 0 and len(names_T2) > 0, "No pkl files！"


imgshape = (128, 128, 128)

imgshape_4 = (imgshape[0] // 4, imgshape[1] // 4, imgshape[2] // 4)
imgshape_2 = (imgshape[0] // 2, imgshape[1] // 2, imgshape[2] // 2)

range_flow = 0.4
max_smooth = 1.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


print("📦 Load AE ...")
t1_ae = AutoEncoder().to(device)
t1_ae.load_state_dict(torch.load('./para/encoder/HeartCT/best_ae_ct.pth'))
t1_ae.eval()
for name, param in t1_ae.named_parameters():

    if 'conv2' in name or 'conv3' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False


t2_ae = AutoEncoder().to(device)
t2_ae.load_state_dict(torch.load('./para/encoder/HeartMR/best_ae_ct.pth'))
t2_ae.eval()
for name, param in t2_ae.named_parameters():
    # 只解冻 conv2 和 conv3
    if 'conv2' in name or 'conv3' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

print("✅ AE")


def train_lvl1():
    print("🚀  lvl1 train (1/4 )...")
    model = Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl1(
        2, 3, opt.start_channel, is_train=True, imgshape=imgshape_4, range_flow=range_flow).cuda()


    loss_similarity =CRLoss_MLPPro_Blind(t1_ae=t1_ae, t2_ae=t2_ae, img_shape=imgshape_4, r_blind=1, r_local=4,num_negs=32)

    loss_smooth = smoothloss
    loss_Jdet = neg_Jdet_loss

    transform = SpatialTransform_unit().cuda()
    for param in transform.parameters():
        param.requires_grad = False

    grid = generate_grid(imgshape_4)
    grid = torch.from_numpy(np.reshape(grid, (1,) + grid.shape)).cuda().float()
    ae_params = [p for p in t1_ae.parameters() if p.requires_grad] + \
                [p for p in t2_ae.parameters() if p.requires_grad]

    ae_param_ids = set(id(p) for p in ae_params)


    loss_mlp_params = [p for p in loss_similarity.parameters()
                       if p.requires_grad and id(p) not in ae_param_ids]


    optimizer = torch.optim.Adam([
        {'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': opt.lr},  # STN：正常车速
        {'params': loss_mlp_params, 'lr': opt.lr * 10.0},
        {'params': ae_params, 'lr': 1e-5}
    ])

    model_dir = 'para/ADContraReg/heart_M+B+En+Modal_fold'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    lossall = np.zeros((4, opt.iteration_lvl1 + 1))


    training_generator = Data.DataLoader(
        LUMIR_Multimodal_Dataset(names_T1, names_T2, is_train=True),
        batch_size=1, shuffle=True, num_workers=4)

    step = 0
    while step <= opt.iteration_lvl1:
        for X, Y in training_generator:
            X = X.cuda().float()
            Y = Y.cuda().float()
            reg_code = torch.rand(1, dtype=X.dtype, device=X.device).unsqueeze(dim=0)

            F_X_Y, X_Y, Y_4x, F_xy, _ = model(X, Y, reg_code)


            loss_multiNCC = loss_similarity(X_Y ,Y_4x)
            F_X_Y_norm = transform_unit_flow_to_flow_cuda(F_X_Y.permute(0, 2, 3, 4, 1).clone())
            loss_Jacobian = loss_Jdet(F_X_Y_norm, grid)

            _, _, x, y, z = F_X_Y.shape
            norm_vector = torch.zeros((1, 3, 1, 1, 1), dtype=F_X_Y.dtype, device=F_X_Y.device)
            norm_vector[0, 0, 0, 0, 0] = (z - 1)
            norm_vector[0, 1, 0, 0, 0] = (y - 1)
            norm_vector[0, 2, 0, 0, 0] = (x - 1)
            loss_regulation = loss_smooth(F_X_Y * norm_vector)

            smo_weight = reg_code * max_smooth
            loss = loss_multiNCC + opt.antifold * loss_Jacobian + smo_weight * loss_regulation

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lossall[:, step] = np.array(
                [loss.item(), loss_multiNCC.item(), loss_Jacobian.item(), loss_regulation.item()])
            sys.stdout.write(
                f'\rstep "{step}" -> loss "{loss.item():.4f}" - sim_NCC "{loss_multiNCC.item():.4f}" - Jdet "{loss_Jacobian.item():.10f}" -smo "{loss_regulation.item():.4f}" -reg_c "{reg_code[0].item():.4f}"')
            sys.stdout.flush()

            if (step % opt.checkpoint == 0):

                modelname = model_dir + '/' + model_name + "abdlvl1_" + str(step) + '.pth'
                torch.save(model.state_dict(), modelname)


                torch.save(t1_ae.state_dict(), model_dir + '/encoder/t1_ae_abdlvl1_' + str(step) + '.pth')
                torch.save(t2_ae.state_dict(), model_dir + '/encoder/t2_ae_abdlvl1_' + str(step) + '.pth')



            step += 1
            if step > opt.iteration_lvl1:
                break

def train_lvl2():
    print("Training lvl2...")
    model_lvl1 = Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl1(2, 3, opt.start_channel, is_train=True,
                                                                         imgshape=imgshape_4,
                                                                         range_flow=range_flow).cuda()
    model_dir = 'para/ADContraReg/heart_M+B+En+Modal_fold(NoBN)'
    model_path = natsorted(glob.glob(model_dir + '/' + model_name + "abdlvl1_*.pth"))[-1]
    model_lvl1.load_state_dict(torch.load(model_path))
    print("Loading weight for model_lvl1...", model_path)

    # Freeze model_lvl1 weight
    for param in model_lvl1.parameters():
        param.requires_grad = False
    ae_path_t1 = natsorted(glob.glob(model_dir + "/encoder/t1_ae_abdlvl1_*.pth"))[-1]
    ae_path_t2 = natsorted(glob.glob(model_dir + "/encoder/t2_ae_abdlvl1_*.pth"))[-1]
    t1_ae.load_state_dict(torch.load(ae_path_t1))
    t2_ae.load_state_dict(torch.load(ae_path_t2))

    model = Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl2(2, 3, opt.start_channel, is_train=True,
                                                                    imgshape=imgshape_2, range_flow=range_flow,
                                                                    model_lvl1=model_lvl1).cuda()


    loss_similarity = CRLoss_MLPPro_Blind(t1_ae=t1_ae, t2_ae=t2_ae, img_shape=imgshape_2, r_blind=2, r_local=6,num_negs=64)

    loss_smooth = smoothloss
    loss_Jdet = neg_Jdet_loss

    transform = SpatialTransform_unit().cuda()
    for param in transform.parameters():
        param.requires_grad = False

    grid = generate_grid(imgshape_2)
    grid = torch.from_numpy(np.reshape(grid, (1,) + grid.shape)).cuda().float()
    ae_params = [p for p in t1_ae.parameters() if p.requires_grad] + \
                [p for p in t2_ae.parameters() if p.requires_grad]

    ae_param_ids = set(id(p) for p in ae_params)


    loss_mlp_params = [p for p in loss_similarity.parameters()
                       if p.requires_grad and id(p) not in ae_param_ids]

    optimizer = torch.optim.Adam([
        {'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': opt.lr},  # STN：正常车速
        {'params': loss_mlp_params, 'lr': opt.lr * 10.0},

        {'params': ae_params, 'lr': 1e-5}
    ])
    model_dir = 'para/ADContraReg/heart_M+B+En+Modal_fold(NoBN)'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    lossall = np.zeros((4, opt.iteration_lvl2 + 1))


    training_generator = Data.DataLoader(
        LUMIR_Multimodal_Dataset(names_T1, names_T2, is_train=True),
        batch_size=1, shuffle=True, num_workers=4)

    step = 0
    while step <= opt.iteration_lvl2:
        for X, Y in training_generator:
            X = X.cuda().float()
            Y = Y.cuda().float()
            reg_code = torch.rand(1, dtype=X.dtype, device=X.device).unsqueeze(dim=0)

            F_X_Y, X_Y, Y_4x, F_xy, _ ,_= model(X, Y, reg_code)

            loss_multiNCC = loss_similarity(X_Y ,Y_4x)
            F_X_Y_norm = transform_unit_flow_to_flow_cuda(F_X_Y.permute(0, 2, 3, 4, 1).clone())
            loss_Jacobian = loss_Jdet(F_X_Y_norm, grid)

            _, _, x, y, z = F_X_Y.shape
            norm_vector = torch.zeros((1, 3, 1, 1, 1), dtype=F_X_Y.dtype, device=F_X_Y.device)
            norm_vector[0, 0, 0, 0, 0] = (z - 1)
            norm_vector[0, 1, 0, 0, 0] = (y - 1)
            norm_vector[0, 2, 0, 0, 0] = (x - 1)
            loss_regulation = loss_smooth(F_X_Y * norm_vector)

            smo_weight = reg_code * max_smooth
            loss = loss_multiNCC + opt.antifold * loss_Jacobian + smo_weight * loss_regulation

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            lossall[:, step] = np.array(
                [loss.item(), loss_multiNCC.item(), loss_Jacobian.item(), loss_regulation.item()])
            sys.stdout.write(
                f'\rstep "{step}" -> loss "{loss.item():.4f}" - sim_NCC "{loss_multiNCC.item():.4f}" - Jdet "{loss_Jacobian.item():.10f}" -smo "{loss_regulation.item():.4f}" -reg_c "{reg_code[0].item():.4f}"')
            sys.stdout.flush()

            if (step % opt.checkpoint == 0):
                modelname = model_dir + '/' + model_name + "abdlvl2_" + str(step) + '.pth'
                torch.save(model.state_dict(), modelname)

                torch.save(t1_ae.state_dict(), model_dir + '/encoder/t1_ae_abdlvl2_' + str(step) + '.pth')
                torch.save(t2_ae.state_dict(), model_dir + '/encoder/t2_ae_abdlvl2_' + str(step) + '.pth')

            step += 1
            if step > opt.iteration_lvl2:
                break


def train_lvl3():
    print("Training lvl3...")
    model_lvl1 = Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl1(2, 3, opt.start_channel, is_train=True,
                                                                         imgshape=imgshape_4,
                                                                         range_flow=range_flow).cuda()
    model_lvl2 = Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl2(2, 3, opt.start_channel, is_train=True,
                                                                         imgshape=imgshape_2,
                                                                         range_flow=range_flow, model_lvl1=model_lvl1).cuda()

    model_dir = 'para/ADContraReg/heart_M+B+En+Modal_fold(NoBN)'
    model_path = natsorted(glob.glob(model_dir + "/" + model_name + "abdlvl2_*.pth"))[-1]
    model_lvl2.load_state_dict(torch.load(model_path))
    print("Loading weight for model_lvl2...", model_path)
    ae_path_t1 = natsorted(glob.glob(model_dir + "/encoder/t1_ae_abdlvl2_*.pth"))[-1]
    ae_path_t2 = natsorted(glob.glob(model_dir + "/encoder/t2_ae_abdlvl2_*.pth"))[-1]
    t1_ae.load_state_dict(torch.load(ae_path_t1))
    t2_ae.load_state_dict(torch.load(ae_path_t2))


    for param in model_lvl2.parameters():
        param.requires_grad = False

    model = Miccai2021_LDR_conditional_laplacian_unit_disp_add_lvl3(2, 3, opt.start_channel, is_train=True,
                                                                    imgshape=imgshape, range_flow=range_flow,
                                                                    model_lvl2=model_lvl2).cuda()


    loss_similarity = CRLoss_MLPPro_Blind(t1_ae=t1_ae, t2_ae=t2_ae,img_shape=imgshape,r_blind=3,r_local=8,num_negs=128 )

    loss_smooth = smoothloss
    loss_Jdet = neg_Jdet_loss

    transform = SpatialTransform_unit().cuda()
    for param in transform.parameters():
        param.requires_grad = False

    grid = generate_grid(imgshape)
    grid = torch.from_numpy(np.reshape(grid, (1,) + grid.shape)).cuda().float()
    ae_params = [p for p in t1_ae.parameters() if p.requires_grad] + \
                [p for p in t2_ae.parameters() if p.requires_grad]

    ae_param_ids = set(id(p) for p in ae_params)


    loss_mlp_params = [p for p in loss_similarity.parameters()
                       if p.requires_grad and id(p) not in ae_param_ids]


    optimizer = torch.optim.Adam([
        {'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': opt.lr},  # STN：正常车速
        {'params': loss_mlp_params, 'lr': opt.lr * 10.0 },

        {'params': ae_params, 'lr': 1e-5}
    ])
    model_dir = 'para/ADContraReg/heart_M+B+En+Modal_fold(NoBN)'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    lossall = np.zeros((4, opt.iteration_lvl3 + 1))


    training_generator = Data.DataLoader(
        LUMIR_Multimodal_Dataset(names_T1, names_T2, is_train=True),
        batch_size=1, shuffle=True, num_workers=4)

    step = 0
    while step <= opt.iteration_lvl3:
        for X, Y in training_generator:
            X = X.cuda().float()
            Y = Y.cuda().float()
            reg_code = torch.rand(1, dtype=X.dtype, device=X.device).unsqueeze(dim=0)

            F_X_Y, X_Y, Y_4x, F_xy, _,_,_ = model(X, Y, reg_code)

            loss_multiNCC = loss_similarity(X_Y ,Y_4x)
            F_X_Y_norm = transform_unit_flow_to_flow_cuda(F_X_Y.permute(0, 2, 3, 4, 1).clone())
            loss_Jacobian = loss_Jdet(F_X_Y_norm, grid)

            _, _, x, y, z = F_X_Y.shape
            norm_vector = torch.zeros((1, 3, 1, 1, 1), dtype=F_X_Y.dtype, device=F_X_Y.device)
            norm_vector[0, 0, 0, 0, 0] = (z - 1)
            norm_vector[0, 1, 0, 0, 0] = (y - 1)
            norm_vector[0, 2, 0, 0, 0] = (x - 1)
            loss_regulation = loss_smooth(F_X_Y * norm_vector)

            smo_weight = reg_code * max_smooth
            loss = loss_multiNCC + opt.antifold * loss_Jacobian + smo_weight * loss_regulation

            optimizer.zero_grad()
            loss.backward()

            optimizer.step()

            lossall[:, step] = np.array(
                [loss.item(), loss_multiNCC.item(), loss_Jacobian.item(), loss_regulation.item()])
            sys.stdout.write(
                f'\rstep "{step}" -> loss "{loss.item():.4f}" - sim_NCC "{loss_multiNCC.item():.4f}" - Jdet "{loss_Jacobian.item():.10f}" -smo "{loss_regulation.item():.4f}" -reg_c "{reg_code[0].item():.4f}"')
            sys.stdout.flush()

            if (step % opt.checkpoint == 0):
                modelname = model_dir + '/' + model_name + "abdlvl3_" + str(step) + '.pth'
                torch.save(model.state_dict(), modelname)

                torch.save(t1_ae.state_dict(), model_dir + '/encoder/t1_ae_abdlvl3_' + str(step) + '.pth')
                torch.save(t2_ae.state_dict(), model_dir + '/encoder/t2_ae_abdlvl3_' + str(step) + '.pth')

            step += 1
            if step > opt.iteration_lvl3:
                break
    np.save(model_dir + '/loss' + model_name + 'abdlvl3.npy', lossall)



if __name__ == '__main__':
    start_t = datetime.now()
    train_lvl1()
    train_lvl2()
    train_lvl3()
    end_t = datetime.now()
    total_t = end_t - start_t
    print("\nTime Sum: ", total_t.total_seconds())
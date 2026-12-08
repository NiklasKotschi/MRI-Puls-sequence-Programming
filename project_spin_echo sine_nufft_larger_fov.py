"""
One-line-per-TR sine readout — full k-span, larger-FOV NUFFT (no kspan shrink).

PHYSICS / TIMING
    Same spin echo as sine_working_gibbs_ringing.py. Gx = Gmax sin(π t/T)
    (half-sine, starts/ends at 0). After prephasing,
    kx(t) = ∓(N/2) cos(π t/T); echo at ADC centre.
    Constant Gy during the same window bends each zig-zag leg into a sine.
    Prephaser + PE sit AFTER the 180°, concatenated into the SAME gradient
    event as the sine (adc.delay = duration(prephaser)). get_kspace()
    starts at 0 each ADC block: a separate gx_pre never enters the ADC traj,
    so the echo would be labelled at Nyquist → centre image + 4 corner
    quarters. After the 180°, signs are NOT conjugated: +sine uses
    gx_pre = −pre_area. TEd2 includes t_pre + T/2.

KSPAN = N  (both x and y) — Gx / Gy are NOT reduced
    Sine PARKS many samples at the ends (Gx≈0). At full N those points sit
    at k = ±N/2 → ±π. Bright FOV/2 copies in x (parked kx), darker ones in
    y (first/last PE lines at ky Nyquist).

    A 3× NUFFT grid does NOT separate them. Δk is still 1/FOV, so the
    large image is a 3×3 of FOV-tiles; a head that fills the FOV overlaps
    the centre crop. traj = k/N · 2π also keeps k=64 at ±π for ANY im_size.

RECON  (native FOV + recon-side rim, same 0.52 as kspan)
    Keep the gradients. Reconstruct N×N, traj = k/N · 2π (full brain).
    |dk| DCF kills parked sine ends. Separable Tukey then zeros |kx| and
    |ky| beyond 0.52 · N/2 — that is kspan, applied as weights, not as
    weaker Gx/Gy. The 3× FOV figure is diagnostic only (shows the tiles).
    FFT of the reshaped ADC is invalid (non-uniform kx); display only.
"""
# %% S0. SETUP env
import MRzeroCore as mr0
import pypulseq as pp

import numpy as np
import torch
import matplotlib.pyplot as plt

# makes the ex folder your working directory
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.chdir(os.path.abspath(os.path.dirname(__file__)))
# for interactive separate plots in Ipython
import matplotlib
matplotlib.use('Qt5Agg')
plt.ion()

experiment_id = 'project_spin_echo_SE_EPI_sine_osfov'


# %% S1. SETUP sys

# choose the scanner limits
system = pp.Opts(
    max_grad=28, grad_unit='mT/m', max_slew=150, slew_unit='T/m/s',
    rf_ringdown_time=20e-6, rf_dead_time=100e-6,
    adc_dead_time=20e-6
)


# %% S2. DEFINE the sequence
seq = pp.Sequence(system)

# Define FOV and resolution
fov = 1000e-3
Nread = 128
Nphase = 128
slice_thickness = 8e-3  # slice

# Dwell and rise_time must be integer multiples of grad_raster_time.
# adc.delay must be >= adc_dead_time (20 µs here) and on the same raster.
dwell = 2 * system.grad_raster_time
rise = np.ceil(system.adc_dead_time / system.grad_raster_time) * system.grad_raster_time

# Define rf events

rf1, _, _ = pp.make_sinc_pulse(
    flip_angle=90 * np.pi / 180, duration=1e-3,
    slice_thickness=slice_thickness, apodization=0.5, time_bw_product=4,
    system=system, return_gz=True
)
rf2, _, _ = pp.make_sinc_pulse(
    flip_angle=180 * np.pi / 180, duration=1e-3, phase_offset=90 * np.pi / 180,
    slice_thickness=slice_thickness, apodization=0.5, time_bw_product=4,
    system=system, return_gz=True
)
# rf1 = pp.make_block_pulse(flip_angle=90 * np.pi / 180, duration=1e-3, system=system)

# Half-sine Gx: G(t) = Gmax sin(π t/T), area = Nread (full ±N/2).
# Prephaser + PE sit AFTER the 180°, in the same gradient event as the sine.
# get_kspace() starts at 0 each block — a separate gx_pre never enters the
# ADC trajectory, so the echo is labelled at Nyquist (centre + 4 corners).
dt = system.grad_raster_time
n = int(round(Nread * dwell / dt))
T = n * dt
wf = np.sin(np.pi * np.arange(n) / n)
kspan = float(Nread)
dky = kspan / Nphase
wf *= kspan / (np.sum(wf) * dt)

gp_dur = 1e-3
pre_area = kspan / 2
gx_pre0 = pp.make_trapezoid(channel='x', area=pre_area, duration=gp_dur, system=system)
gy_ro = pp.make_trapezoid(channel='y', area=dky, duration=T, system=system)


def trap_to_wf(g, dt):
    t0 = getattr(g, 'delay', 0) or 0.0
    times = np.array([
        t0,
        t0 + g.rise_time,
        t0 + g.rise_time + g.flat_time,
        t0 + g.rise_time + g.flat_time + g.fall_time,
    ])
    amps = np.array([0.0, g.amplitude, g.amplitude, 0.0])
    ng = max(int(round(pp.calc_duration(g) / dt)), 1)
    t = (np.arange(ng) + 0.5) * dt
    w = np.interp(t, times, amps, left=0.0, right=0.0)
    area = float(w.sum() * dt)
    if abs(area) > 1e-12 and abs(g.area) > 1e-12:
        w = w * (g.area / area)
    return w


def pad_to(w, n):
    if len(w) < n:
        return np.pad(w, (0, n - len(w)))
    return w[:n]


wf_gy_ro = pad_to(trap_to_wf(gy_ro, dt), n)
n_pre = int(round(pp.calc_duration(gx_pre0) / dt))
adc = pp.make_adc(num_samples=Nread, duration=T, delay=n_pre * dt, system=system)

ct = pp.calc_rf_center(rf2)[0]  # 180° isocenter after rf2.delay
t_pre = n_pre * dt
TEmin = 2 * max(
    pp.calc_duration(rf1),
    ct + rf2.ringdown_time + t_pre + T / 2,
)
TE = 20e-3
if TE < TEmin:
    TE = TEmin
    print(f'TE too short, setting to {TE * 1e3:.2f} ms')

# 90-centre → 180-centre = TE/2
TEd1 = TE / 2 - pp.calc_duration(rf1)
# 180-centre → prephaser → echo at mid-sine
TEd2 = TE / 2 - ct - rf2.ringdown_time - t_pre - T / 2
assert TEd1 >= 0 and TEd2 > 0, 'TE still too short for RF / gx_pre / readout'

# ======
# CONSTRUCT SEQUENCE
# ======
offset = 0.5
for ii in range(-Nphase // 2, Nphase // 2):
    # After the 180°: no k-flip on these lobes. +sine starts at −kx.
    if ii % 2:
        gx_pre = pp.make_trapezoid(
            channel='x', area=+pre_area, duration=gp_dur, system=system)
        wf_ro = -wf
    else:
        gx_pre = pp.make_trapezoid(
            channel='x', area=-pre_area, duration=gp_dur, system=system)
        wf_ro = wf
    gp = pp.make_trapezoid(
        channel='y', area=dky * (ii + offset), duration=gp_dur, system=system)
    wf_x = np.concatenate([pad_to(trap_to_wf(gx_pre, dt), n_pre), wf_ro])
    wf_y = np.concatenate([pad_to(trap_to_wf(gp, dt), n_pre), wf_gy_ro])
    nmax = max(len(wf_x), len(wf_y))
    gx_all = pp.make_arbitrary_grad(
        channel='x', waveform=pad_to(wf_x, nmax), system=system, first=0, last=0)
    gy_all = pp.make_arbitrary_grad(
        channel='y', waveform=pad_to(wf_y, nmax), system=system, first=0, last=0)
    seq.add_block(rf1)
    seq.add_block(pp.make_delay(TEd1))
    seq.add_block(rf2)
    seq.add_block(pp.make_delay(TEd2))
    seq.add_block(adc, gx_all, gy_all)
    seq.add_block(pp.make_delay(5))


# %% S3. CHECK, PLOT and WRITE the sequence  as .seq
# Check whether the timing of the sequence is correct
ok, error_report = seq.check_timing()
if ok:
    print('Timing check passed successfully')
else:
    print('Timing check failed. Error listing follows:')
    [print(e) for e in error_report]

# PLOT sequence
mr0.util.pulseq_plot(seq)

# Prepare the sequence output for the scanner
seq.set_definition('FOV', [fov, fov, slice_thickness])
seq.set_definition('Name', 'gre')
seq.write('out/external.seq')
seq.write('out/' + experiment_id + '.seq')


# %% S4: SETUP Phantom on which we can run the MR sequence external.seq
sz = [128, 128]

if 1:
    # (i) load a phantom object from file
    # obj_p = mr0.VoxelGridPhantom.load_mat('../data/phantom2D.mat')
    obj_p = mr0.VoxelGridPhantom.load_mat('../data/numerical_brain_cropped.mat')
    obj_p = obj_p.interpolate(sz[0], sz[1], 1)

# Manipulate loaded data
    obj_p.T2dash[:] = 30e-3
    obj_p.D *= 0
    obj_p.B0 *= 1    # alter the B0 inhomogeneity
    # Store PD and B0 for comparison
    PD = obj_p.PD.squeeze()
    B0 = obj_p.B0.squeeze()
else:
    # or (ii) set phantom  manually to a pixel phantom.
    obj_p = mr0.CustomVoxelPhantom(
        # Coordinate system is [-0.5, 0.5]^3
        pos=[[-0.4, -0.4, 0], [-0.4, -0.2, 0], [-0.3, -0.2, 0], [-0.2, -0.2, 0], [-0.1, -0.2, 0]],
        PD=[1.0, 1.0, 0.5, 0.5, 0.5],
        T1=1.0,
        T2=0.1,
        T2dash=0.1,
        D=0.0,
        B0=0,
        voxel_size=0.1,
        voxel_shape="box"
    )
    # Store PD for comparison
    PD = obj_p.generate_PD_map()
    B0 = torch.zeros_like(PD)

# obj_p.plot()
obj_p.size = torch.tensor([fov, fov, slice_thickness])
# Convert Phantom into simulation data
obj_p = obj_p.build()


# %% S5:. SIMULATE  the external.seq file and add acquired signal to ADC plot

# Read in the sequence
seq0 = mr0.Sequence.import_file(f'out/{experiment_id}.seq')
seq0.plot_kspace_trajectory()
kspace_loc = seq0.get_kspace()
# Simulate the sequence
graph = mr0.compute_graph(seq0, obj_p, 200, 1e-3)
signal = mr0.execute_graph(graph, seq0, obj_p)

# PLOT sequence with signal in the ADC subplot
sp_adc, t_adc = mr0.util.pulseq_plot(seq, signal=signal.numpy())

# %% S6:. NUFFT reconstruction with density compensation
# Zhengguo Tan <zhengguo.tan@gmail.com>

print('> NUFFT native FOV + recon rim window (Gx/Gy still full)')

import torchkbnufft as tkbn

kxy = kspace_loc[:, :2].clone().float()
k_lines = kxy.reshape(Nphase, Nread, 2)
print('get_kspace min/max kx, ky:',
      float(kxy[:, 0].min()), float(kxy[:, 0].max()),
      float(kxy[:, 1].min()), float(kxy[:, 1].max()))
print('echo kx (should be ~0):', float(k_lines[:, Nread // 2, 0].mean()))
# Echo sample of each line → kx=0 (guards a residual Nyquist label)
k_lines[:, :, 0] = k_lines[:, :, 0] - k_lines[:, Nread // 2, 0].unsqueeze(1)
kxy = k_lines.reshape(-1, 2)

# |dk| DCF: sine ends have Gx≈0, so they must get ~0 weight
dk = torch.diff(kxy, dim=0, prepend=kxy[:1]).reshape(Nphase, Nread, 2)
dk[:, 0, :] = dk[:, 1, :]
dcf_speed = (dk ** 2).sum(-1).sqrt().reshape(-1)

traj = kxy.T / Nread * (2 * np.pi)
kdat = signal.squeeze().reshape(1, 1, -1)

# Diagnostic: 3× FOV with NO rim window — neighbour tiles overlap the crop.
N_im = 3 * Nread
nufft_big = tkbn.KbNufftAdjoint(im_size=[N_im, N_im])
img_osfov = nufft_big(
    kdat * dcf_speed.reshape(1, 1, -1), traj).squeeze()
c0 = (N_im - Nread) // 2

# Image: native FOV. Separable Tukey = kspan 0.52, as weights not gradients.
# Bright x copies: parked |kx|≈N/2. Darker y copies: |ky|≈N/2 PE lines.


def tukey1d(k, kzero, alpha=0.5):
    a = k.abs()
    kpass = (1.0 - alpha) * kzero
    w = torch.ones_like(a)
    mid = (a > kpass) & (a < kzero)
    w[mid] = 0.5 * (1.0 + torch.cos(
        np.pi * (a[mid] - kpass) / (kzero - kpass)))
    w[a >= kzero] = 0.0
    return w


kzero = 0.52 * (Nread / 2)
taper = tukey1d(kxy[:, 0], kzero) * tukey1d(kxy[:, 1], kzero)
dcf = (dcf_speed * taper).reshape(1, 1, -1)
print('rim window kzero =', kzero, '  kept samples:',
      int((taper > 0).sum()), '/', taper.numel())

nufft_adj = tkbn.KbNufftAdjoint(im_size=[Nread, Nread])
img_nufft = nufft_adj(kdat * dcf, traj).squeeze()


# %% S6: MR IMAGE RECON of signal ::: #####################################

fig = plt.figure()
plt.subplot(411)
plt.title('ADC signal')
plt.plot(torch.real(signal), label='real')
plt.plot(torch.imag(signal), label='imag')

# this adds ticks at the correct position szread
plt.xticks(np.arange(0, Nphase * Nread, Nread))
plt.grid()

kspace = torch.reshape(signal, (Nphase, Nread)).clone().t()
kspace[:, 0::2] = torch.flip(kspace[:, 0::2], [0])
spectrum = torch.fft.ifftshift(kspace)
space = torch.fft.ifft2(spectrum)
space = torch.fft.fftshift(space)


plt.subplot(345)
plt.title('k-space')
mr0.util.imshow(np.abs(kspace.numpy()))
plt.subplot(349)
plt.title('k-space_r')
mr0.util.imshow(np.log(np.abs(kspace.numpy())))

plt.subplot(346)
plt.title('NUFFT N×N + 0.52 rim')
mr0.util.imshow(np.abs(img_nufft))
plt.colorbar()
plt.subplot(3, 4, 10)
plt.title('NUFFT-phase')
mr0.util.imshow(np.angle(img_nufft), vmin=-np.pi, vmax=np.pi)
plt.colorbar()

# % compare with original phantom obj_p.PD
plt.subplot(348)
plt.title('phantom PD')
mr0.util.imshow(obj_p.recover().PD.squeeze())
plt.subplot(3, 4, 12)
plt.title('phantom B0')
mr0.util.imshow(obj_p.recover().B0.squeeze())

plt.figure()
plt.title(f'3× FOV diagnostic (no rim window): tiles overlap lime crop')
mr0.util.imshow(np.abs(img_osfov.detach().cpu().numpy()))
plt.gca().add_patch(plt.Rectangle(
    (c0, c0), Nread, Nread, fill=False, edgecolor='lime', linewidth=2))
plt.colorbar()

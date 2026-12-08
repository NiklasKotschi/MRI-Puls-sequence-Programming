"""
exC01_spinecho_2D — 2D spin-echo imaging  (part C)

PHYSICS
    90° — TE/2 — 180° — TE/2 — echo. Same encoding as GRE (Gx during ADC,
    Gy blips) but the 180° *flips k-space* (k → −k). Phase-encode lobes must
    be placed with that in mind (often after the 180°, or with a pre-180
    blip that the 180° conjugates). Contrast is T2 (not T2*). Long TE → CSF
    bright, parenchyma dark.

STARTER CODE
    90° — delay — 180° — ADC. Nphase=1, no imaging gradients yet.

TASKS
    1. Compute TE, TE/2, TR in code.
    2. Add frequency-encode so the GRE coincides with the spin echo (ADC center).
    3. Repeat Nphase times with recovery; all echoes same height when TR is long.
    4. Inspect k-trajectory: 180° jumps k. Then add phase encodes correctly.
    5. Longer TE → T2w (liquor only).  6. Shortest TR that still looks good.

pp.calc_duration / calc_rf_center help land the echo in the ADC middle.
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

experiment_id = 'project_spin_echo_SE_EPI_zigzag'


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
    flip_angle=180 * np.pi / 180, duration=1e-3, phase_offset = 90 * np.pi / 180,
    slice_thickness=slice_thickness, apodization=0.5, time_bw_product=4,
    system=system, return_gz=True
)
# rf1 = pp.make_block_pulse(flip_angle=90 * np.pi / 180, duration=1e-3, system=system)

# Define other gradients and ADC events
gx = pp.make_trapezoid(
    channel='x', flat_area=Nread, flat_time=Nread * dwell,
    rise_time = dwell/2+system.adc_dead_time, system=system)
gx_ = pp.make_trapezoid(
    channel='x', flat_area=-Nread, flat_time=Nread * dwell,
    rise_time = dwell/2+system.adc_dead_time, system=system)
adc = pp.make_adc(
    num_samples=Nread, duration=Nread * dwell,
    delay=0, system=system)
# Gy on for the whole Gx (ramps+plateau) → parallelogram / "trapezoid" k-space, not a rectangle
gy = pp.make_trapezoid(channel='y', area=1, duration=pp.calc_duration(gx), system=system)
# +area/2 before the 180°: 180° flips kx → −A/2, then +gx crosses 0 at ADC centre
gx_pre = pp.make_trapezoid(channel='x', area=+(gx.area / 2+gx.amplitude*(dwell/2+adc.delay)), system=system)



gp_dur = 1e-3

ct = pp.calc_rf_center(rf2)[0]  # 180° isocenter after rf2.delay
t_pre = max(pp.calc_duration(gx_pre), gp_dur)
TEmin = 2 * max(
    pp.calc_duration(rf1) + t_pre,
    ct + rf2.ringdown_time + pp.calc_duration(gx) / 2,
)
TE = 20e-3
if TE < TEmin:
    TE = TEmin
    print(f'TE too short, setting to {TE * 1e3:.2f} ms')

# 90-centre → 180-centre = TE/2  (block lasts max(delay, gx_pre, gp))
TEd1 = TE / 2 - pp.calc_duration(rf1)
# 180-centre → echo at mid-gx
TEd2 = TE / 2 - ct - rf2.ringdown_time - pp.calc_duration(gx) / 2
assert TEd1 >= t_pre and TEd2 > 0, 'TE still too short for RF / gx_pre / readout'

# ======
# CONSTRUCT SEQUENCE
# ======
#normal spin echo with k-space sampling from bottom to top
# for ii in range(-Nphase // 2, Nphase // 2):
#     gp = pp.make_trapezoid(channel='y', area=-ii, duration=gp_dur, system=system)
#     seq.add_block(rf1)
#     seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
#     seq.add_block(rf2)
#     seq.add_block(pp.make_delay(TEd2))
#     seq.add_block(adc, gx)
#     seq.add_block(pp.make_delay(5))



#normal spin echo with zig zag trajectory from bottom to top

# for ii in range(-Nphase // 2, Nphase // 2):
#     gp = pp.make_trapezoid(channel='y', area=-ii, system=system)
#     seq.add_block(rf1)
#     seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
#     seq.add_block(rf2)
#     seq.add_block(pp.make_delay(TEd2))
#     if ii % 2:
#         # gx_pre = pp.make_trapezoid(channel='x', area=+(gx.area / 2+gx.amplitude*(dwell/2+adc.delay)), system=system)
#         seq.add_block(adc, gx, gy)
#     else:
#         # gx_pre = pp.make_trapezoid(channel='x', area=-(gx.area / 2+gx.amplitude*(dwell/2+adc.delay)), system=system)
#         seq.add_block(adc, gx_, gy)
#     seq.add_block(pp.make_delay(5))
# pre_area = gx.area / 2 #+ gx.amplitude * (dwell / 2 + adc.delay)
# A_gy = 1.0
# offset = A_gy / 2
# for ii in range(-Nphase // 2, Nphase // 2):
#     gp = pp.make_trapezoid(channel='y', area=-(ii+offset), duration=gp_dur, system=system)
#     # Prephaser must be built BEFORE the 180°, and its sign must match ±gx
#     if ii % 2:  # odd: -gx, so after the flip start at +kx
#         gx_pre = pp.make_trapezoid(channel='x', area=-pre_area, system=system)
#         gx_ro = gx_
#     else:       # even: +gx, so after the flip start at -kx
#         gx_pre = pp.make_trapezoid(channel='x', area=+pre_area, system=system)
#         gx_ro = gx
#     seq.add_block(rf1)
#     seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
#     seq.add_block(rf2)
#     seq.add_block(pp.make_delay(TEd2))

#     seq.add_block(adc, gx_ro,gy)
#     seq.add_block(pp.make_delay(5))




# Silent EPI, multi-shot (segmented): split the sine across Nshots excitations.
# Single-shot train is ~Nphase*T_line (hundreds of ms) >> T2* → blur.
# Each shot plays n_lines half-sines, recovers 5 s, then the next ky strip.
seq = pp.Sequence(system)

Nshots = 1
assert Nphase % Nshots == 0, 'Nphase must be divisible by Nshots'
n_lines = Nphase // Nshots

dt = system.grad_raster_time
n_delay = int(np.ceil(system.adc_dead_time / dt))
n_line = int(round(Nread * dwell / dt))
T_line = n_line * dt
T_shot = n_lines * T_line
# kspan < N: sine ends stay inside ±π so NUFFT does not wrap FOV/2 copies
# (same factor as the working one-line sine script).
kspan = 0.48 * Nread
Gmax = kspan * np.pi / (2 * T_line)
gy_amp = (n_lines * kspan / Nphase) / T_shot
# area of one half-sine of amplitude A over T_line:  2 A T_line / π  = Δky
# dky = kspan / Nphase          # 1 line in k-units
# A_gy = dky * np.pi / (2 * T_line)

# t = np.arange(n_lines * n_line)
# # one PE half-sine per Gx half-wave (same phase as |sin| envelope, or aligned to lobes)
# sine_gy = A_gy * np.sin(np.pi * (t % n_line) / n_line)
sine_gx = Gmax * np.sin(np.pi * np.arange(n_lines * n_line) / n_line)
sine_gy = np.full(n_lines * n_line, gy_amp)

def trap_to_wf(g, dt):
    """Raster a trapezoid onto the gradient grid (mid-interval samples)."""
    t0 = g.delay
    times = np.array([
        t0,
        t0 + g.rise_time,
        t0 + g.rise_time + g.flat_time,
        t0 + g.rise_time + g.flat_time + g.fall_time,
    ])
    amps = np.array([0.0, g.amplitude, g.amplitude, 0.0])
    n = int(round(pp.calc_duration(g) / dt))
    t = (np.arange(n) + 0.5) * dt
    w = np.interp(t, times, amps)
    area = w.sum() * dt
    if abs(area) > 1e-12:
        w = w * (g.area / area)
    return w

# Prephaser MUST sit in the same gradient event as the sine. get_kspace()
# starts at 0 each block; a separate gx_pre block never enters the ADC traj,
# so the echo is labelled at Nyquist → centre image + 4 corner quarters.
gx_pre = pp.make_trapezoid(
    channel='x', area=-kspan / 2, duration=1e-3, system=system)
wf_gx_pre = trap_to_wf(gx_pre, dt)
wf_gx = np.concatenate([wf_gx_pre, np.zeros(n_delay), sine_gx, [0.0]])

adc_delay = (len(wf_gx_pre) + n_delay) * dt
adc_epi = pp.make_adc(
    num_samples=n_lines * Nread, duration=T_shot,
    delay=adc_delay, system=system)

ct = pp.calc_rf_center(rf2)[0]
t_rf2_after_center = pp.calc_duration(rf2) - ct
t_pre = pp.calc_duration(gx_pre)
t_echo_in_sine = n_delay * dt + (n_lines // 2) * T_line + T_line / 2
gp_dur = 1e-3
c = 0.0030692935485839845
for s in range(Nshots):
    area_y = -kspan / 2 #+ s * n_lines * kspan / Nphase +c
    if abs(area_y) < 1e-6:  # pypulseq rejects a zero-area trapezoid
        area_y = 1e-7
    gp = pp.make_trapezoid(
        channel='y', area=area_y, system=system)
    wf_gy = np.concatenate([trap_to_wf(gp, dt), np.zeros(n_delay), sine_gy, [0.0]])
    nmax = max(len(wf_gx), len(wf_gy))
    gx_all = pp.make_arbitrary_grad(
        channel='x', waveform=np.pad(wf_gx, (0, nmax - len(wf_gx))),
        first=0, last=0, system=system)
    gy_all = pp.make_arbitrary_grad(
        channel='y', waveform=np.pad(wf_gy, (0, nmax - len(wf_gy))),
        first=0, last=0, system=system)

    TEmin = 2 * max(
        pp.calc_duration(rf1),
        t_rf2_after_center + t_pre + t_echo_in_sine,
    )
    TE = max(20e-3, TEmin) + 2 * dt
    TEd1 = TE / 2 - pp.calc_duration(rf1)
    TEd2 = TE / 2 - t_rf2_after_center - t_pre - t_echo_in_sine
    assert TEd1 >= 0 and TEd2 >= 0

    seq.add_block(rf1)
    seq.add_block(pp.make_delay(TEd1))
    seq.add_block(rf2)
    seq.add_block(pp.make_delay(TEd2))
    seq.add_block(adc_epi, gx_all, gy_all)
    # seq.add_block(pp.make_delay(5))

print(f'Segmented silent EPI: {Nshots} shots × {n_lines} lines, '
      f'Train/shot = {T_shot * 1e3:.1f} ms, TE = {TE * 1e3:.1f} ms')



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
    obj_p.B0 *= 0    # set to 1 later to show EPI warping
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
obj_p.size=torch.tensor([fov, fov, slice_thickness]) 
# Convert Phantom into simulation data
obj_p = obj_p.build()


# %% S5:. SIMULATE  the external.seq file and add acquired signal to ADC plot

# Read in the sequence 
seq0 = mr0.Sequence.import_file("out/external.seq")
 
seq0.plot_kspace_trajectory()
kspace_loc = seq0.get_kspace()
# Simulate the sequence
graph = mr0.compute_graph(seq0, obj_p, 200, 1e-3)
signal = mr0.execute_graph(graph, seq0, obj_p)

# PLOT sequence with signal in the ADC subplot
sp_adc, t_adc = mr0.util.pulseq_plot(seq, signal=signal.numpy())

# %% S6:. NUFFT reconstruction with density compensation
# Zhengguo Tan <zhengguo.tan@gmail.com>

print('> NUFFT recon with density compensation function')

import torchkbnufft as tkbn

# Use the k of the ADC samples (same moments as the Bloch signal).
# An analytic sine integral disagrees on even/odd lobes → N/2 ghosts on the sides.
kxy = kspace_loc[:, :2].clone()
print('get_kspace min/max kx, ky:',
      float(kxy[:, 0].min()), float(kxy[:, 0].max()),
      float(kxy[:, 1].min()), float(kxy[:, 1].max()))

# If prephaser never entered this traj, kx starts near 0 and the echo sits at Nyquist.
ns = n_lines * Nread
if float(kxy[:, 0].min()) > -0.3 * kspan:
    kxy[:, 0] = kxy[:, 0] - 0.5 * kspan
if float(kxy[:, 1].max()) < 0.4 * kspan:
    for s in range(Nshots):
        kxy[s * ns:(s + 1) * ns, 1] = (
            kxy[s * ns:(s + 1) * ns, 1]
            + (-0.5 * kspan + s * n_lines * kspan / Nphase)
        )

# k = ±N/2 → ±π on an N-grid; sine parks there and the NUFFT kernel wraps
# into the four corners. Reconstruct a 2× FOV (same Δx, twice the pixels):
#   k_rad = 2π k FOV / N_im  with FOV=2, N_im=2N  →  still  k/N * 2π
# Do not divide k by 2 — that only interpolates the same FOV (crop = zoom).
osf = 2
traj = kxy[:, :2].T / Nread * np.pi * 2

img_shape = [osf * Nread, osf * Nread]

# |Δk| per sample, per shot (shot boundaries are not k-space speed)
dcf = torch.zeros(kxy.shape[0], dtype=kxy.dtype)
for s in range(Nshots):
    sl = kxy[s * ns:(s + 1) * ns]
    dk = sl[1:] - sl[:-1]
    spd = torch.zeros(ns, dtype=kxy.dtype)
    spd[1:] = (dk ** 2).sum(-1).sqrt()
    spd[0] = spd[1]
    dcf[s * ns:(s + 1) * ns] = spd

kdat = signal.squeeze().reshape(1, 1, -1)
dcf = dcf.reshape(1, 1, -1)

nufft_adj = tkbn.KbNufftAdjoint(im_size=img_shape)
img_os = nufft_adj(kdat * dcf, traj).squeeze()
c0 = (osf - 1) * Nread // 2
img_nufft = img_os[c0:c0 + Nread, c0:c0 + Nread]

import numpy as np
import matplotlib.pyplot as plt

traj = kspace_loc[:, :2].T / Nread * np.pi * 2  # (2, Nsamples)
kx, ky = traj[0].cpu().numpy(), traj[1].cpu().numpy()

# Reshape to (Nphase, Nread)
kx = kx.reshape(Nphase, Nread)
ky = ky.reshape(Nphase, Nread)

# Mean ky per line
ky_center = ky.mean(axis=1)

# plt.figure()
# plt.plot(np.arange(Nphase), ky_center, 'o-')
# plt.xlabel('Phase-encode line index')
# plt.ylabel('Mean ky [rad/vox]')
# plt.grid()
# plt.title('Mean ky per acquired line')

# plt.figure()
# plt.hist(ky.ravel(), bins=64)
# plt.xlabel('ky [rad/vox]')
# plt.ylabel('Number of samples')
# plt.title('Sampling density along ky')
# plt.grid()

# %% S6: MR IMAGE RECON of signal ::: #####################################
import numpy as np
import matplotlib.pyplot as plt

# After simulation:
kxy = kspace_loc[:, :2].clone()           # (Nsamples, 2)
ns = n_lines * Nread                       # samples per shot

# Reshape to (Nshots, ns, 2)
kxy_shot = kxy.reshape(Nshots, ns, 2)

# Mean k per shot (in Pulseq "k-units", before any rad/vox scaling)
kx_center = kxy_shot.mean(dim=1)[:, 0].cpu().numpy()
ky_center = kxy_shot.mean(dim=1)[:, 1].cpu().numpy()


ky_target = -kspan / 2 + (np.arange(Nshots) + 0.5) * n_lines * kspan / Nphase
constant = ky_target-ky_center
print("constant=", constant)
c_new = c -constant.mean()
print("c_new",c_new)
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

# plt.subplot(346)
# plt.title('FFT-magnitude')
# mr0.util.imshow(np.abs(space.numpy()))
# plt.colorbar()
# plt.subplot(3, 4, 10)
# plt.title('FFT-phase')
# mr0.util.imshow(np.angle(space.numpy()), vmin=-np.pi, vmax=np.pi)
# plt.colorbar()

plt.subplot(346)
plt.title('FFT-magnitude nufft')
mr0.util.imshow(np.abs(img_nufft))
plt.colorbar()
plt.subplot(3,4,10)
plt.title('FFT-phase nufft')
mr0.util.imshow(np.angle(img_nufft), vmin=-np.pi, vmax=np.pi)
plt.colorbar()

# % compare with original phantom obj_p.PD
plt.subplot(348)
plt.title('phantom PD')
mr0.util.imshow(obj_p.recover().PD.squeeze())
plt.subplot(3, 4, 12)
plt.title('phantom B0')
mr0.util.imshow(obj_p.recover().B0.squeeze())
 
 
 


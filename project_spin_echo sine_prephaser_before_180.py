"""
One-line-per-TR sine readout — same recon as sine_working_gibbs_ringing.py,
but gx_pre + PE sit BEFORE the 180° (Cartesian / zig-zag timing).

PHYSICS / TIMING
    90° — gx_pre + PE — 180° — TE/2 — half-sine ADC.
    The 180° conjugates k → −k, so signs ARE flipped:
        even (+sine): gx_pre = +pre_area → after flip start at −kx
        odd  (−sine): gx_pre = −pre_area → after flip start at +kx
        PE: gp = −dky·(i+1/2)  (same as zig-zag)
    ADC delay = 0; sine and Gy-ro are their own block (no concatenate,
    no pad_to). TEd2 = TE/2 − (180 after-centre) − T/2.

    get_kspace() is ADC-local and is not used for NUFFT. Analytical
    S-curve after the 180° flip (echo at mid-ADC).

KSPAN = 0.52 N  (both x and y)
    Sine PARKS at the ends. Full N → ±π → FOV/2 copies. Same 0.52 as
    the concatenated file. NEVER scale traj by k.max().

RECON
    Do NOT use get_kspace() for NUFFT here. ADC-local k misses the
    pre-180° lobes and even/odd ±sine then disagree in kx → two dark
    vertical stripes (left/right halves). Analytical:
        even: kx = −(kspan/2) cos(π t),  odd: kx = +(kspan/2) cos(π t)
        ky = dky·(i+1/2) + dky·t
    Echo is at t=1/2. kx from ±(kspan/2)cos(π t) — the played-wf
    integral re-broke even/odd (left/right stripes). Same |dk| DCF +
    Tukey alpha=0.5 as sine_working_gibbs_ringing.py.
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

experiment_id = 'project_spin_echo_SE_EPI_sine_pre180'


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

# Half-sine Gx: G(t) = Gmax sin(π t/T). Prephaser + PE are a SEPARATE
# block before rf2 (180° conjugates them). ADC delay = 0.
dt = system.grad_raster_time
n = int(round(Nread * dwell / dt))
T = n * dt
wf = np.sin(np.pi * np.arange(n) / n)
# Same kspan as sine_working_gibbs_ringing.py (not 1.0: that parks on ±π).
kspan = 1 * Nread
dky = kspan / Nphase
wf *= kspan / (np.sum(wf) * dt)

gx = pp.make_arbitrary_grad(
    channel='x', waveform=wf, system=system, first=0, last=0)
gx_ = pp.make_arbitrary_grad(
    channel='x', waveform=-wf, system=system, first=0, last=0)
adc = pp.make_adc(num_samples=Nread, duration=T, delay=0, system=system)
gy = pp.make_trapezoid(
    channel='y', area=dky, duration=pp.calc_duration(gx), system=system)

gp_dur = 1e-3
pre_area = kspan / 2
gx_pre0 = pp.make_trapezoid(
    channel='x', area=pre_area, duration=gp_dur, system=system)

ct = pp.calc_rf_center(rf2)[0]  # 180° isocenter after rf2.delay
t_pre = max(pp.calc_duration(gx_pre0), gp_dur)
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
# 180-centre → echo at mid-sine
TEd2 = TE / 2 - ct - rf2.ringdown_time - pp.calc_duration(gx) / 2
assert TEd1 >= t_pre and TEd2 > 0, 'TE still too short for RF / gx_pre / readout'

# ======
# CONSTRUCT SEQUENCE
# ======
offset = 0.5
for ii in range(-Nphase // 2, Nphase // 2):
    gp = pp.make_trapezoid(
        channel='y', area=-dky * (ii + offset), duration=gp_dur, system=system)
    # Prephaser BEFORE the 180°; sign matches ±sine so the flip starts at ∓kx
    if ii % 2:  # odd: −sine, after the flip start at +kx
        gx_pre = pp.make_trapezoid(
            channel='x', area=-pre_area, duration=gp_dur, system=system)
        gx_ro = gx_
    else:       # even: +sine, after the flip start at −kx
        gx_pre = pp.make_trapezoid(
            channel='x', area=+pre_area, duration=gp_dur, system=system)
        gx_ro = gx
    seq.add_block(rf1)
    seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
    seq.add_block(rf2)
    seq.add_block(pp.make_delay(TEd2))
    seq.add_block(adc, gx_ro, gy)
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

print('> NUFFT recon: cosine S-curve (even/odd) + working-file DCF')

import torchkbnufft as tkbn

# Cosine S-curve after 180° (echo at t=1/2). Do not integrate raster Gx
# for kx: that mismatched ±sine and brought the left/right stripes back.
t = (torch.arange(Nread, dtype=torch.float32) + 0.5) / Nread
ii_int = torch.arange(-Nphase // 2, Nphase // 2)
odd = (ii_int % 2).ne(0)[:, None]
ii = ii_int.to(dtype=torch.float32)
kmax = 0.5 * kspan
kx = torch.where(
    odd,
    kmax * torch.cos(np.pi * t),
    -kmax * torch.cos(np.pi * t),
)
ky = dky * (ii[:, None] + offset) + dky * t
kxy = torch.stack((kx, ky), dim=-1).reshape(-1, 2)
print('cosine kx/ky min/max:',
      float(kx.min()), float(kx.max()), float(ky.min()), float(ky.max()))
if hasattr(signal, 'device'):
    kxy = kxy.to(device=signal.device)

dk = torch.diff(kxy, dim=0, prepend=kxy[:1]).reshape(Nphase, Nread, 2)
dk[:, 0, :] = dk[:, 1, :]
dcf = (dk ** 2).sum(-1).sqrt().reshape(1, 1, -1)

kmax_acq = float(0.5 * kspan)
kr = torch.sqrt(kxy[:, 0]**2 + kxy[:, 1]**2) / kmax_acq
alpha = 0.5
taper = torch.ones_like(kr)
rim = kr > (1.0 - alpha)
taper[rim] = 0.5 * (1.0 + torch.cos(
    np.pi * (kr[rim].clamp(max=1.0) - (1.0 - alpha)) / alpha))
taper[kr >= 1.0] = 0.0
dcf = (dcf * taper).reshape(1, 1, -1)

traj = kxy.T / Nread * (2 * np.pi)
print('traj rad min/max:', float(traj.min()), float(traj.max()))
img_shape = [Nread, Nread]
kdat = signal.squeeze().reshape(1, 1, -1)

nufft_adj = tkbn.KbNufftAdjoint(im_size=img_shape)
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
plt.title('FFT-magnitude nufft')
mr0.util.imshow(np.abs(img_nufft))
plt.colorbar()
plt.subplot(3, 4, 10)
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

"""
Zig-zag (non-blipped) 2D spin echo — parallelogram / diagonal k-space.

PHYSICS / TIMING
    Same 90° — TE/2 — 180° — TE/2 — echo as Cartesian (TEd1, TEd2, TE=20 ms,
    5 s recovery). Gy stays ON for the whole Gx (ramps + plateau), so each
    readout is a diagonal. Alternating ±Gx makes a zig-zag raster.
    Prephaser BEFORE the 180°, sign matched to the coming ±Gx (even: +pre
    then +Gx; odd: −pre then −Gx). offset = 1/2 on the PE blip centres
    each parallelogram on a half-integer ky.

WHY NUFFT (not FFT)
    Samples are off the Cartesian grid. Pipe DCF
    (calc_density_compensation_function) + KbNufftAdjoint is the image.
    Speed along each diagonal is roughly constant, so Pipe DCF is enough
    (no |dk| DCF). traj = k / N * 2π.
    reshape(signal, (Nphase, Nread)).T and flip of even columns is ONLY
    for displaying ADC as a matrix / a fake FFT. Odd lines were acquired
    right→left; NUFFT does not flip — get_kspace() already has the true kx.

KSPAN (y only, 0.55 N)
    With Δky = 1 and 128 lines, ky reached ±64 = ±π. First/last lines sat
    on Nyquist → top half of the brain wrapped to the bottom edge (FOV/2
    ghost). Gx is a trapezoid that flies through ±kmax, so x does not park
    on ±π and is left at full N. Now:
        Δky = kspan/Nphase,  Gy area = Δky,  PE = −Δky·(i+1/2)
    Cost: slightly less y-resolution. Remaining “theoretical” artifacts:
    diagonal NUFFT streaks; B0*=1 warps along the diagonal.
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
    num_samples=2*Nread, duration=Nread * dwell,
    delay=0, system=system)
# Gy on for the whole Gx (ramps+plateau) → parallelogram / "trapezoid" k-space
# kspan < N: first/last lines stay inside ±π so FOV/2 halves do not wrap to
# the top and bottom edges (same trick as the sine script).
kspan =  Nread
dky = kspan / Nphase
gy = pp.make_trapezoid(channel='y', area=dky, duration=pp.calc_duration(gx), system=system)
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
pre_area = gx.area / 2 #+ gx.amplitude * (dwell / 2 + adc.delay)
offset = 0.5
for ii in range(-Nphase // 2, Nphase // 2):
    gp = pp.make_trapezoid(channel='y', area=-dky * (ii + offset), duration=gp_dur, system=system)
    # Prephaser must be built BEFORE the 180°, and its sign must match ±gx
    if ii % 2:  # odd: -gx, so after the flip start at +kx
        gx_pre = pp.make_trapezoid(channel='x', area=-pre_area, system=system)
        gx_ro = gx_
    else:       # even: +gx, so after the flip start at -kx
        gx_pre = pp.make_trapezoid(channel='x', area=+pre_area, system=system)
        gx_ro = gx
    seq.add_block(rf1)
    seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
    seq.add_block(rf2)
    seq.add_block(pp.make_delay(TEd2))

    seq.add_block(adc, gx_ro,gy)
    seq.add_block(pp.make_delay(5))




#spin echo with sine trajectory
# T = Nread * dwell
# n = int(round(T/system.grad_raster_time))
# Gmax = Nread * np.pi/(2*T)
# t = np.linspace(0,np.pi,n)
# waveform = Gmax * np.sin(t)
# gx = pp.make_arbitrary_grad(channel = "x", waveform = waveform, system = system, first = 0, last = 0)
# adc = pp.make_adc(num_samples=Nread, duration=T, phase_offset=0, delay=0, system=system)
# gx_pre = pp.make_trapezoid(channel='x', area=+gx.area / 2, duration=1e-3, system=system)


# for ii in range(-Nphase // 2, Nphase // 2):
#     gp = pp.make_trapezoid(channel='y', area=-ii, duration=gp_dur, system=system)
#     gy_blip = pp.make_trapezoid(channel='y', area=1, duration=pp.calc_duration(gx), system=system)
    
#     seq.add_block(rf1)
#     seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
#     seq.add_block(rf2)
#     seq.add_block(pp.make_delay(TEd2))
#     seq.add_block(adc, gx)
    # seq.add_block(pp.make_delay(5))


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
obj_p.size=torch.tensor([fov, fov, slice_thickness]) 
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

print('> NUFFT recon with density compensation function')

import torchkbnufft as tkbn

# kspace_loc: (Nsamples, 2) or (Nsamples, 3)
traj = kspace_loc[:, :2].T          # (2, Nsamples)
traj = traj / Nread * np.pi * 2     # rad/voxel

img_shape = [Nread, Nread]

# Density compensation
dcf = tkbn.calc_density_compensation_function(ktraj=traj, im_size=img_shape)

# Data: complex, shape (Nsamples,)
kdat = signal.squeeze().reshape(1, 1, -1)  # (1, 1, Nsamples)
dcf = dcf.reshape(1, 1, -1)

nufft_adj = tkbn.KbNufftAdjoint(im_size=img_shape)
img_nufft = nufft_adj(kdat * dcf, traj).squeeze()

import numpy as np
import matplotlib.pyplot as plt

traj = kspace_loc[:, :2].T / Nread * np.pi * 2  # (2, Nsamples)
kx, ky = traj[0].cpu().numpy(), traj[1].cpu().numpy()

# Reshape to (Nphase, Nread)
kx = kx.reshape(Nphase, 2*Nread)
ky = ky.reshape(Nphase, 2*Nread)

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

fig = plt.figure()
plt.subplot(411)
plt.title('ADC signal')
plt.plot(torch.real(signal), label='real')
plt.plot(torch.imag(signal), label='imag')

# this adds ticks at the correct position szread
plt.xticks(np.arange(0, Nphase * Nread, Nread))
plt.grid()

kspace = torch.reshape(signal, (Nphase, 2*Nread)).clone().t()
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
 
 
 


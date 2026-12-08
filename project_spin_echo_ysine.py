"""
2D spin echo with a sinusoidal ky WIGGLE on otherwise Cartesian lines.

PHYSICS / TIMING
    One spin echo per TR (same TEd1/TEd2 as Cartesian). Gx is a normal
    trapezoid (flat readout). During the ADC, Gy is a zero-net-area
    sinusoid (one cycle, peak excursion = 4 k-units). That BENDS each
    line in ky but does not replace phase encoding: gp = −ii still sets
    the line (minus because gp is before the 180°). Integral of Gy over
    the readout is 0, so ky at the end of the line equals ky at the start
    plus the PE offset only.
    dwell = 10× raster (longer readout than the other scripts). B0 *= 0.

WHY THIS EXISTS
    Trajectory-shape demo: shallow sine arcs, still almost Cartesian
    coverage. Lines do not park at ±π, so no kspan shrink.

RECON
    NUFFT only (no FFT, no even/odd flip). Pipe DCF, 20 iterations, then
    dcf /= dcf.mean() so the overall scale is 1. traj = k · 2π / N.
    get_kspace() rows must match signal order 1-to-1.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import MRzeroCore as mr0
import pypulseq as pp
import torchkbnufft as tkbn

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.chdir(os.path.abspath(os.path.dirname(__file__)))
plt.ion()

experiment_id = 'exC01_spin_echo_sine_y_nufft'

# %% S1. Scanner limits
system = pp.Opts(
    max_grad=28, grad_unit='mT/m', max_slew=150, slew_unit='T/m/s',
    rf_ringdown_time=20e-6, rf_dead_time=100e-6,
    adc_dead_time=20e-6,
)
seq = pp.Sequence(system)

# %% S2. Geometry and timing
fov = 1000e-3
Nread = 128
Nphase = 128
slice_thickness = 8e-3
sz = [Nread, Nphase]

dwell = 10 * system.grad_raster_time
readout_time = Nread * dwell
adc_delay = np.ceil(system.adc_dead_time / system.grad_raster_time) * system.grad_raster_time

rf1, _, _ = pp.make_sinc_pulse(
    flip_angle=np.pi / 2, duration=1e-3,
    slice_thickness=slice_thickness, apodization=0.5, time_bw_product=4,
    system=system, return_gz=True,
)
rf2, _, _ = pp.make_sinc_pulse(
    flip_angle=np.pi, duration=1e-3, phase_offset=np.pi / 2,
    slice_thickness=slice_thickness, apodization=0.5, time_bw_product=4,
    system=system, return_gz=True,
)

# One sampled sine arc per TR. The x gradient is a conventional flat readout.
# The y gradient is a zero-net-area sinusoid during the ADC. Therefore it bends
# the k-space path in y but does not shift the k-space centre from one end of
# the readout to the other.
gx = pp.make_trapezoid(
    channel='x', flat_area=Nread, flat_time=readout_time,
    rise_time=adc_delay, system=system,
)
adc = pp.make_adc(
    num_samples=Nread, duration=readout_time,
    delay=0, system=system,
)

# Match the ADC centre to the middle of the flat readout.
# The gradient area accumulated before the first acquired sample is approximately
# half of the total readout area, so the x prephaser is +area/2 before 180 deg.
gx_pre = pp.make_trapezoid(
    channel='x', area=+gx.area / 2, duration=1e-3, system=system,
)

gp_dur = 1e-3

# A modest y excursion makes visibly curved/sinusoidal arcs while preserving
# robust coverage. Its integral is zero, so phase encoding remains defined by gp.
dt = system.grad_raster_time
n_ro = int(round(readout_time / dt))
t = (np.arange(n_ro) + 0.5) * dt
sine_cycles = 1

# Choose a peak y excursion of four phase-encode cells in k units. This is a
# trajectory-shape parameter, not the phase-encode step. Keep it smaller than
# about 0.2*Nphase for well-conditioned coverage.
ky_excursion = 4.0
Gy_amp = ky_excursion * np.pi / (2 * readout_time)
wy = Gy_amp * np.sin(2 * np.pi * sine_cycles * t / readout_time)

# Include a leading zero for an exact raster duration that can be placed beside gx.
# The arbitrary waveform starts and ends at zero, and its integral is zero.
gy_sine = pp.make_arbitrary_grad(
    channel='y', waveform=np.r_[wy, 0.0], first=0, last=0, system=system,
)

# TE: 90 centre -> 180 centre -> ADC-centre spin echo.
ct180 = pp.calc_rf_center(rf2)[0]
t_pre = max(pp.calc_duration(gx_pre), gp_dur)
TEmin = 2 * max(
    pp.calc_duration(rf1) + t_pre,
    ct180 + rf2.ringdown_time + pp.calc_duration(gx) / 2,
)
TE = max(20e-3, TEmin + 2 * dt)
TEd1 = TE / 2 - pp.calc_duration(rf1)
TEd2 = TE / 2 - ct180 - rf2.ringdown_time - pp.calc_duration(gx) / 2
assert TEd1 >= t_pre and TEd2 >= 0

# %% S3. Sequence construction
# gp is before the 180-degree pulse. The 180-degree refocuser reverses the
# transverse phase history, hence the minus sign in gp.area.
for ii in range(-Nphase // 2, Nphase // 2):
    gp = pp.make_trapezoid(
        channel='y', area=-ii, duration=gp_dur, system=system,
    )

    seq.add_block(rf1)
    seq.add_block(gx_pre, gp, pp.make_delay(TEd1))
    seq.add_block(rf2)
    seq.add_block(pp.make_delay(TEd2))

    # During ADC: Gx traverses the line; the zero-area Gy sinusoid bends it.
    # This is non-Cartesian data, so reconstruction below uses NUFFT.
    seq.add_block(adc, gx, gy_sine)
    seq.add_block(pp.make_delay(5.0))

print(f'TE = {TE * 1e3:.2f} ms, {Nphase} spin echoes, sine ky excursion = {ky_excursion:.1f} k-units')

# %% S4. Validate, export and visualize the sequence
ok, error_report = seq.check_timing()
if not ok:
    print('Timing check failed:')
    for err in error_report:
        print(err)
else:
    print('Timing check passed successfully')

mr0.util.pulseq_plot(seq)
seq.set_definition('FOV', [fov, fov, slice_thickness])
seq.set_definition('Name', 'spin_echo_sine_y_nufft')
seq.write('out/external.seq')
seq.write(f'out/{experiment_id}.seq')

# %% S5. Phantom and simulation
obj_p = mr0.VoxelGridPhantom.load_mat('../data/numerical_brain_cropped.mat')
obj_p = obj_p.interpolate(sz[0], sz[1], 1)
obj_p.T2dash[:] = 30e-3
obj_p.D *= 0
obj_p.B0 *= 0
PD = obj_p.PD.squeeze()
B0 = obj_p.B0.squeeze()
obj_p.size = torch.tensor([fov, fov, slice_thickness])
obj_p = obj_p.build()

seq0 = mr0.Sequence.import_file(f'out/{experiment_id}.seq')
seq0.plot_kspace_trajectory()
kspace_loc = seq0.get_kspace()

graph = mr0.compute_graph(seq0, obj_p, 200, 1e-3)
signal = mr0.execute_graph(graph, seq0, obj_p)
mr0.util.pulseq_plot(seq, signal=signal.numpy())

# %% S6. NUFFT reconstruction
# kspace_loc must have one row per ADC sample and must be passed in exactly the
# same order as signal. This is the correct reconstruction for the bent arcs.
kxy = kspace_loc[:, :2].to(torch.float32).clone()
kdat = signal.squeeze()
assert kxy.shape[0] == kdat.numel(), (kxy.shape, kdat.shape)

print(
    'ADC k-space min/max (kx, ky):',
    float(kxy[:, 0].min()), float(kxy[:, 0].max()),
    float(kxy[:, 1].min()), float(kxy[:, 1].max()),
)

# In MRzero k units, +/-N/2 maps to +/-pi radians/voxel for an N-pixel image.
traj = kxy.T * (2 * np.pi / Nread)
img_shape = [Nread, Nphase]

dcf = tkbn.calc_density_compensation_function(
    ktraj=traj, im_size=img_shape, num_iterations=20,
)
dcf = dcf / dcf.mean()

nufft_adj = tkbn.KbNufftAdjoint(im_size=img_shape)
img_nufft = nufft_adj(
    (kdat.reshape(1, 1, -1) * dcf.reshape(1, 1, -1)), traj,
).squeeze()

# %% S7. Diagnostics and plots
plt.figure(figsize=(6, 6))
plt.plot(kxy[:, 0].cpu(), kxy[:, 1].cpu(), '.', ms=0.4)
plt.gca().set_aspect('equal')
plt.xlabel('kx [MRzero k-units]')
plt.ylabel('ky [MRzero k-units]')
plt.title('ADC k-space trajectory: sine-bent Cartesian lines')
plt.grid()

plt.figure(figsize=(12, 8))
plt.subplot(2, 3, 1)
plt.plot(torch.real(signal).cpu())
plt.plot(torch.imag(signal).cpu())
plt.title('ADC signal')
plt.grid()

plt.subplot(2, 3, 2)
mr0.util.imshow(torch.abs(img_nufft).cpu())
plt.title('NUFFT magnitude')
plt.colorbar()

plt.subplot(2, 3, 3)
mr0.util.imshow(torch.angle(img_nufft).cpu(), vmin=-np.pi, vmax=np.pi)
plt.title('NUFFT phase')
plt.colorbar()

plt.subplot(2, 3, 4)
mr0.util.imshow(PD.cpu())
plt.title('Phantom PD')

plt.subplot(2, 3, 5)
mr0.util.imshow(B0.cpu())
plt.title('Phantom B0')

plt.tight_layout()
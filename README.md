# NavFusion

**GPS/IMU vehicle state estimation on KITTI, and what to do when GPS disappears.**

[![License: MIT](https://img.shields.io/github/license/Prennoy99/navfusion?color=blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/EKF-pure%20NumPy-013243?logo=numpy&logoColor=white)

After 10–15 s without GPS, an Extended Kalman Filter written from scratch in NumPy is **3.6 m** off
on average. Integrating the same IMU from the same starting point, without the filter, is
**9.6 m** off (validation drive, 29 simulated outages over 5 noise seeds).

![EKF and dead reckoning through simulated GPS outages on a KITTI drive](assets/outages_B_2011_09_30_drive_0018.png)

*Top: the drive, with a zoom on the outage where dead reckoning ends up worst. Bottom: position error
over time, with GPS outages shaded and the filter's own 2σ uncertainty in light blue.*

## Why this project

Every production ADAS navigation stack has to keep localising through tunnels, urban canyons and
parking structures, where GNSS drops out and the filter has only a drifting MEMS IMU left. NavFusion
tells that story in three acts on real KITTI Raw drives:

1. **Dead reckoning.** Integrating a MEMS-grade IMU alone drifts within seconds.
2. **Classical EKF.** An 8-state GPS/IMU Extended Kalman Filter (position, velocity, yaw, and
   accelerometer/gyro biases) with a non-holonomic constraint. It is accurate while GPS is
   available, but during outages it falls back to integrating the IMU.
3. **EKF + learned velocity measurement** *(next, not built yet)*. During GPS outages, a small LSTM
   will read the last 2 s of IMU data and predict body-frame velocity *with its own uncertainty*.
   That prediction enters the EKF as a pseudo-measurement through the Kalman gain, so it never
   overwrites the state. The learned part enhances the classical filter and does not replace it.

## Status

Acts 1 and 2 are done. Act 3 is next, followed by the final evaluation.

- [x] KITTI OXTS downloader (~40 MB via HTTP range requests instead of ~91 GB)
- [x] OXTS loader, WGS84 → ENU transform, simulated 1 Hz GPS and MEMS IMU
- [x] Dead reckoning baseline
- [x] 8-state EKF with bias estimation and non-holonomic constraint
- [x] GPS outage simulation
- [ ] LSTM velocity pseudo-measurement (training notebook + neural EKF)
- [ ] Evaluation (ATE / RPE / yaw error over 2 test drives × 2 outage patterns × 5 seeds)
- [ ] Trajectory animation, Streamlit dashboard, CI, Docker

All numbers on this page come from the validation drive, which was also used to tune the filter. The two
test drives stay untouched until the final evaluation.

## Contents

- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Act 1: dead reckoning](#act-1-dead-reckoning)
- [Act 2: the EKF with GPS](#act-2-the-ekf-with-gps)
- [When the GPS drops out](#when-the-gps-drops-out)
- [Method](#method)
- [Tests](#tests)
- [Data](#data)
- [References](#references)

## Architecture

```mermaid
flowchart LR
    OXTS["KITTI OXTS<br/>RTK GPS + IMU"]

    subgraph SIM["Simulated sensors, seeded"]
        GPS["Noisy GPS<br/>1 Hz, σ = 2.5 m"]
        IMU["MEMS IMU<br/>~10 Hz, bias + noise"]
        OUT["GPS outages"]
    end

    subgraph EKF["8-state EKF"]
        PRED["Predict<br/>integrate the IMU"]
        UPD["Update<br/>Kalman gain"]
        PRED --> UPD
        UPD -->|"next step"| PRED
    end

    DR["Dead reckoning"]
    LSTM["LSTM velocity + uncertainty<br/>(planned)"]
    NHC["Non-holonomic constraint<br/>lateral velocity ≈ 0"]
    EVAL["Error against<br/>ground truth"]

    OXTS --> GPS --> OUT -->|"fixes that survive"| UPD
    OXTS --> IMU --> PRED
    IMU -.-> LSTM
    LSTM -.->|"during outages"| UPD
    IMU --> DR --> EVAL
    NHC --> UPD
    UPD --> EVAL
    OXTS -->|"ground truth only"| EVAL

    classDef planned stroke-dasharray: 5 5
    class LSTM planned
```

The filters only ever see the simulated sensors. The RTK-grade OXTS data is used only for ground
truth and, later, for training labels. Feeding it to the filter would correct the estimate towards
the ground truth itself and make every method look excellent.

## Quick start

```bash
git clone https://github.com/Prennoy99/navfusion.git
cd navfusion
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
bash data/download_data.sh      # OXTS GPS/IMU only (~40 MB)
```

Then run both filters through the simulated GPS outages:

```bash
python -m navfusion.visualization.plot_outages            # --pattern A plots the short gaps
```

```text
GPS outages on 2011_09_30_drive_0018, 5 seeds. Errors in m, mean over outages; 'at return' = just before the first fix after the outage is applied.
  pattern  outages mean len    at return EKF/DR    RMS in outage EKF/DR   NEES (2)
  A             62     1.9s       1.76 / 1.81            1.64 / 1.65         1.50
  B             29    12.1s       3.61 / 9.57            2.63 / 4.83         1.01
  plot saved to assets/outages_B_2011_09_30_drive_0018.png
```

Everything random is seeded, so you should get the same numbers and the figure at the top of this page.

## Act 1: dead reckoning

Integrating the MEMS IMU alone, even from a perfect initial state, drifts by ~6 m after 10 s,
~145 m after 60 s and ~1 km by the end of the 290 s validation drive (mean over 5 noise seeds).
An accelerometer bias b alone gives b·t²/2; a gyro bias additionally rotates the whole velocity
vector, so the error keeps growing in the wrong direction.

![Dead reckoning drift on the validation drive](assets/dead_reckoning_2011_09_30_drive_0018.png)

```bash
python -m navfusion.visualization.plot_dead_reckoning
```

## Act 2: the EKF with GPS

The EKF fuses the MEMS IMU (prediction at ~10 Hz) with the noisy 1 Hz GPS fixes. A non-holonomic
constraint (a car does not slide sideways, so its lateral body velocity ≈ 0) is applied as a
pseudo-measurement at every IMU step. The filter is initialised from the GPS alone.

On the validation drive (5 noise seeds, first 30 s excluded) the EKF halves the raw GPS error:
**1.64 ± 0.05 m** position RMSE against 3.52 m for the raw fixes, with 1.5° yaw RMSE. It is also
*consistent*: the position NEES (error squared, weighted by the filter's own covariance) averages
1.7 and the GPS innovation NIS 1.9, against an ideal of 2 for both. So its uncertainty estimate
can be trusted, which matters once the GPS goes away. The IMU biases are observable while GPS is
available and converge to the values injected by the simulator within about a minute:

![EKF on the validation drive](assets/ekf_2011_09_30_drive_0018.png)

```bash
python -m navfusion.visualization.plot_ekf
```

## When the GPS drops out

Outages are simulated by removing 1 Hz GPS epochs (the IMU keeps running), in two seeded patterns,
never within the first 60 s of a drive:

- **Pattern A** loses 10% of the epochs in 1–3 s gaps (urban canyon).
- **Pattern B** loses 10–15 s blocks at least 30 s apart (tunnels).

During an outage the EKF keeps integrating the IMU with its *estimated* biases removed, and the
non-holonomic constraint keeps the velocity aligned with the car. To isolate what that is worth,
dead reckoning restarts from the EKF's state at the start of each outage, so both begin from the
same point:

| Validation drive, 5 seeds | Outages | Error when GPS returns, EKF / DR | RMS error in outage, EKF / DR |
|---|---|---|---|
| Pattern A (1–3 s gaps) | 62 | 1.76 m / 1.81 m | 1.64 m / 1.65 m |
| Pattern B (10–15 s outages) | 29 | **3.61 m / 9.57 m** | **2.63 m / 4.83 m** |

Short gaps are harmless. In long outages, bias estimation plus the constraint cut the error when
GPS returns by about 2.7×, and the RMS error during the outage by about 1.8×. That makes the EKF
alone a strong baseline that a learned component has to beat.

The filter's uncertainty also grows sensibly while GPS is gone. Over the long outages the position
NEES averages 1.0 against an ideal of 2, so on average the filter is somewhat conservative rather
than overconfident.

## Method

**State.** East/north position and velocity, heading, and the three IMU biases that matter in 2D:

```math
x = \begin{bmatrix} p_x & p_y & v_x & v_y & \psi & b_{ax} & b_{ay} & b_{gz} \end{bmatrix}^\top
```

**Prediction.** The inputs are forward and left acceleration and yaw rate,
$`u = (a_f, a_l, \omega_u)`$. The estimated biases are removed, and the acceleration is rotated into
the ENU frame with the heading at the *middle* of the step:

```math
\begin{aligned}
\omega &= \omega_u - b_{gz} \\
a &= R\left(\psi + \tfrac{1}{2}\omega\,\Delta t\right) \begin{bmatrix} a_f - b_{ax} \\ a_l - b_{ay} \end{bmatrix} \\
p' &= p + v\,\Delta t + \tfrac{1}{2} a\,\Delta t^2 \\
v' &= v + a\,\Delta t \\
\psi' &= \psi + \omega\,\Delta t \\
P' &= F P F^\top + Q
\end{aligned}
```

The mid-step heading matters because the body frame turns during the step. On clean KITTI inputs it
cuts the integration error over 290 s from 94 m to 14 m. The biases are modelled as slow random
walks, and $`F`$ is the analytic Jacobian of this model, checked against finite differences in the
tests.

**Updates.** Every measurement goes through the same Kalman update:

```math
\begin{aligned}
K &= P H^\top \left(H P H^\top + R\right)^{-1} \\
x^+ &= x + K\left(z - h(x)\right) \\
P^+ &= (I - K H)\,P\,(I - K H)^\top + K R K^\top
\end{aligned}
```

The last line is the Joseph form. It keeps the covariance symmetric and positive semi-definite under
rounding, which the shorter $`(I - KH)P`$ does not guarantee.

| Measurement | $`h(x)`$ | $`z`$ | Noise σ | When |
|---|---|---|---|---|
| GPS position | $`(p_x, p_y)`$ | GPS fix | 2.5 m per axis | 1 Hz, when a fix is available |
| Non-holonomic constraint | $`-v_x \sin\psi + v_y \cos\psi`$ | 0 | 0.2 m/s | every IMU step |
| Learned velocity *(planned)* | $`R(\psi)^\top v`$ | LSTM output | predicted by the LSTM | during GPS outages, instead of the constraint |

**Tuning.** The process noise is much larger than the simulated sensor noise (0.5 m/s² against
0.05 m/s² for acceleration), because it also has to cover what a 2D model ignores, such as road
grade and body roll. With the bare sensor noise the filter was badly overconfident, with a position
NEES of about 22 against an ideal of 2.

## Tests

```bash
pytest          # 72 tests on synthetic data, so no KITTI download is needed
ruff check .
```

They cover the coordinate transforms (against `pymap3d`), the Jacobians (against finite differences),
covariance health, yaw wrap-around, bias convergence on a synthetic circle, and the outage simulator.

## Data

[KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) (Geiger et al., *Vision meets
Robotics: The KITTI Dataset*, IJRR 2013), licensed CC BY-NC-SA 3.0. Only the OXTS GPS/IMU streams of
8 drives are used: 5 for training, 1 for validation, 2 for testing.

The simulated GPS and IMU are seeded, so every method sees identical noise:

![Ground truth vs simulated GPS on the validation drive](assets/gps_track_2011_09_30_drive_0018.png)

```bash
python -m navfusion.data.inspect_drive   # integrity checks for all drives + this figure
```

## References

- M. Brossard, A. Barrau, S. Bonnabel, *AI-IMU Dead-Reckoning*, IEEE T-IV 2020.

## License

[MIT](LICENSE) for the code. The KITTI data keeps its own license.

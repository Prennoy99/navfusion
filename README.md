# NavFusion

**GPS/IMU vehicle state estimation on KITTI, and what to do when GPS disappears.**

[![tests](https://github.com/Prennoy99/navfusion/actions/workflows/ci.yml/badge.svg)](https://github.com/Prennoy99/navfusion/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/Prennoy99/navfusion?color=blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/EKF-pure%20NumPy-013243?logo=numpy&logoColor=white)

After 10–15 s without GPS, plain IMU integration is **7.2 m** off on average. An Extended Kalman Filter
written from scratch in NumPy is **4.7 m** off, and **1.6 m** once it also uses GPS velocity and
wheel speed, as production cars do. Measured on two real drives that were never used for tuning,
with simulated sensor errors and GPS outages ([results](#results-on-the-test-drives)).

![Animation: three position estimates through a 30 s GPS outage on a KITTI highway drive](assets/outage.gif)

*Test drive 0042 through a 30 s outage, noise seed 0, at 4× speed. Left: the view follows the true car.
Right: the position error.*

## Why this project

Every production ADAS navigation stack has to keep localising through tunnels, urban canyons and
parking structures, where GNSS drops out and the filter has only a drifting MEMS IMU left. NavFusion
tells that story in three acts on real KITTI Raw drives:

1. **Dead reckoning.** Integrating a MEMS-grade IMU alone drifts within seconds.
2. **Classical EKF.** A GPS/IMU Extended Kalman Filter (position, velocity, yaw, and
   accelerometer/gyro biases) with a non-holonomic constraint. It is accurate while GPS is
   available, but during outages it falls back to integrating the IMU.
3. **Aided EKF.** The same filter with two more sensors that production cars carry: the GPS
   receiver's own velocity, which gives an accurate heading before the signal is lost, and wheel
   speed, which keeps working in the tunnel. The filter calibrates the wheel's scale error online.

## Status

All three acts are built and evaluated on the test drives.

- [x] KITTI OXTS downloader (~40 MB via HTTP range requests instead of ~91 GB)
- [x] OXTS loader, WGS84 → ENU transform, simulated 1 Hz GPS and MEMS IMU
- [x] Dead reckoning baseline
- [x] EKF with bias estimation and non-holonomic constraint
- [x] GPS outage simulation (short gaps, 10–15 s and 30 s)
- [x] Aided EKF: GPS velocity and wheel speed with online scale calibration
- [x] Experiment with a learned (LSTM) velocity measurement
- [x] Evaluation (ATE / RPE / yaw error over 2 test drives × 3 outage patterns × 5 seeds)
- [x] Trajectory animation
- [x] Tests on every push (GitHub Actions)
- [x] Streamlit dashboard

The filters were tuned on one validation drive, and the numbers in the three acts below come from that
drive unless stated otherwise. The two test drives were evaluated only after all settings were fixed.

## Contents

- [Results on the test drives](#results-on-the-test-drives)
- [Dashboard](#dashboard)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Act 1: dead reckoning](#act-1-dead-reckoning)
- [Act 2: the EKF with GPS](#act-2-the-ekf-with-gps)
- [When the GPS drops out](#when-the-gps-drops-out)
- [Act 3: the aided EKF](#act-3-the-aided-ekf)
- [Does learning help?](#does-learning-help)
- [Method](#method)
- [Limits and next steps](#limits-and-next-steps)
- [Code map](#code-map)
- [Tests](#tests)
- [Data](#data)
- [References](#references)

## Results on the test drives

Mean position error at the moment GPS returns, over all outages of both drives (5 noise seeds each):

| Outage length | Count | Dead reckoning | EKF | Aided EKF | Runs won by the aided EKF against the EKF |
|---|---|---|---|---|---|
| 1–3 s gaps | 30 | 1.9 m | 1.9 m | **1.1 m** | 10 of 10 |
| 10–15 s | 17 | 7.2 m | 4.7 m | **1.6 m** | 10 of 10 |
| 30 s | 10 | 36.2 m | 5.1 m | **3.1 m** | 7 of 10 |

![Every outage on the test drives as a dot, by method and outage length](assets/test_outages.png)

One 30 s outage on each drive, noise seed 0:

![Track and position error through a 30 s outage on both test drives](assets/test_drives.png)

Per drive, mean ± standard deviation over the seeds. ATE is the RMS position error inside the outages,
without aligning the tracks first. NEES compares the filter's error with its own uncertainty: 2 is ideal,
and larger means overconfident.

| Drive | Outage | Error at GPS return, EKF | Aided EKF | Outage ATE, EKF | Aided EKF | NEES, EKF | Aided EKF |
|---|---|---|---|---|---|---|---|
| 0020 | 1–3 s | 1.82 ± 0.28 m | **0.85 ± 0.21 m** | 1.68 ± 0.44 m | **0.85 ± 0.24 m** | 1.1 | 4.0 |
| 0020 | 10–15 s | 3.44 ± 1.52 m | **1.28 ± 0.15 m** | 2.95 ± 1.32 m | **1.05 ± 0.20 m** | 1.3 | 2.9 |
| 0020 | 30 s | 6.15 ± 4.15 m | **3.29 ± 2.04 m** | 4.08 ± 2.13 m | **1.94 ± 1.01 m** | 0.8 | 3.8 |
| 0042 | 1–3 s | 2.12 ± 0.76 m | **1.47 ± 0.41 m** | 2.02 ± 0.74 m | **1.50 ± 0.43 m** | 1.6 | 8.9 |
| 0042 | 10–15 s | 5.41 ± 1.54 m | **1.83 ± 0.86 m** | 3.77 ± 0.89 m | **1.65 ± 0.51 m** | 1.2 | 6.0 |
| 0042 | 30 s | 4.11 ± 2.12 m | **2.89 ± 1.11 m** | 3.96 ± 2.30 m | **1.97 ± 1.26 m** | 0.4 | 1.5 |

What this does and does not show:

- **The gain carries over to new drives.** In 10–15 s outages the aided EKF cuts the error at GPS return by
  about two thirds, and the worst error inside any of those outages falls from 10.3 m to 3.2 m.
- **30 s outages are less certain.** The average improves by 40%, but each drive only has room for one
  such outage per seed, and the aided EKF was worse in 3 of the 10 runs.
- **The aided EKF is overconfident**, most clearly on drive 0042, where its NEES reaches 6–9. Its position
  is better than the plain EKF's, but its reported uncertainty is too small. A system that relies on that
  uncertainty would need to enlarge it first.
- **The two extra sensors are simulated** from the true velocity, and the drives are only about 2 minutes
  long. The seeds change the noise and the outage positions, not the road.

```bash
python -m navfusion.evaluation.run_eval           # prints these tables, writes results/
python -m navfusion.visualization.plot_results    # figures and animation, needs only results/
```

[`results/metrics.csv`](results/metrics.csv) has every run, including RPE, yaw and maximum errors, and
[`results/settings.json`](results/settings.json) every parameter behind them.

## Dashboard

Pick a drive, outage length and noise seed, and compare the methods on the map and over time. It reads the
committed results, so it runs without KITTI or PyTorch:

```bash
pip install -e ".[dashboard]"
streamlit run dashboard/app.py
```

![Dashboard with the error per method, the map and the error over time](assets/dashboard.png)

## Architecture

```mermaid
flowchart LR
    OXTS["KITTI OXTS<br/>RTK GPS + IMU"]

    subgraph SIM["Simulated sensors, seeded"]
        GPS["Noisy GPS, 1 Hz<br/>position σ = 2.5 m<br/>velocity σ = 0.1 m/s"]
        IMU["MEMS IMU<br/>~10 Hz, bias + noise"]
        WHEEL["Wheel speed<br/>~10 Hz, scale error + noise"]
        OUT["GPS outages"]
    end

    subgraph EKF["9-state EKF"]
        PRED["Predict<br/>integrate the IMU"]
        UPD["Update<br/>Kalman gain"]
        PRED --> UPD
        UPD -->|"next step"| PRED
    end

    DR["Dead reckoning"]
    NHC["Non-holonomic constraint<br/>lateral velocity ≈ 0"]
    EVAL["Error against<br/>ground truth"]

    OXTS --> GPS --> OUT -->|"fixes that survive"| UPD
    OXTS --> IMU --> PRED
    OXTS --> WHEEL -->|"aided EKF only"| UPD
    IMU --> DR --> EVAL
    NHC --> UPD
    UPD --> EVAL
    OXTS -->|"ground truth only"| EVAL
```

The filters only ever see the simulated sensors. The RTK-grade OXTS data is used only as ground
truth. Feeding it to the filter would correct the estimate towards the ground truth itself and make
every method look excellent.

KITTI has no wheel-speed data and no velocity output from a consumer GPS receiver, so both are
simulated from the true velocity with realistic errors. The aided results show what the filter does
with such sensors. They are not a test of real ones.

## Quick start

```bash
git clone https://github.com/Prennoy99/navfusion.git
cd navfusion
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
bash data/download_data.sh      # OXTS GPS/IMU only (~40 MB)
```

Then run all three methods through the simulated GPS outages:

```bash
python -m navfusion.visualization.plot_outages   # or --pattern A / C
```

```text
GPS outages on 2011_09_30_drive_0018, 5 seeds. Errors in m, mean over outages.
'at return' = just before the first fix after the outage is applied.
                                  at return            RMS in outage      NEES (ideal 2)
  pattern  outages mean len      DR    EKF  aided       DR    EKF  aided      EKF  aided
  A             62     1.9s    1.81   1.76   0.74     1.65   1.64   0.72     1.50   2.56
  B             29    12.1s    9.57   3.61   1.38     4.83   2.63   1.01     1.01   2.23
  C             20    30.0s   43.92   5.11   2.59    20.72   3.57   1.55     0.74   1.51
  plot saved to assets/outages_B_2011_09_30_drive_0018.png
```

Everything random is seeded, so you should get the same numbers and the figure
[further down](#when-the-gps-drops-out).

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

Outages are simulated by removing 1 Hz GPS epochs (the IMU keeps running), in three seeded patterns,
never within the first 60 s of a drive:

- **Pattern A** loses 10% of the epochs in 1–3 s gaps (urban canyon).
- **Pattern B** loses 10–15 s blocks at least 30 s apart (tunnels).
- **Pattern C** loses 30 s blocks at least 30 s apart (long tunnels).

![Two EKF configurations and dead reckoning through simulated GPS outages on a KITTI drive](assets/outages_B_2011_09_30_drive_0018.png)

*Validation drive. Top: the drive, with a zoom on the outage where dead reckoning ends up worst. Bottom: position error
over time, with GPS outages shaded and the aided filter's own 2σ uncertainty in light green.*

During an outage the EKF keeps integrating the IMU with its *estimated* biases removed, and the
non-holonomic constraint keeps the velocity aligned with the car. To isolate what that is worth,
dead reckoning restarts from the EKF's state at the start of each outage, so both begin from the
same point:

| Validation drive, 5 seeds | Outages | Error when GPS returns, EKF / DR | RMS error in outage, EKF / DR |
|---|---|---|---|
| Pattern A (1–3 s gaps) | 62 | 1.76 m / 1.81 m | 1.64 m / 1.65 m |
| Pattern B (10–15 s outages) | 29 | **3.61 m / 9.57 m** | **2.63 m / 4.83 m** |
| Pattern C (30 s outages) | 20 | **5.11 m / 43.92 m** | **3.57 m / 20.72 m** |

Short gaps are harmless. In 10–15 s outages, bias estimation plus the constraint cut the error when
GPS returns by about 2.7×, and in 30 s outages by about 8.6×.

The filter's uncertainty also grows sensibly while GPS is gone. Over these longer outages the position
NEES averages 0.7–1.0 against an ideal of 2, so on average the filter is somewhat conservative rather
than overconfident.

## Act 3: the aided EKF

Two errors dominate what is left. A **speed** error grows into a position error along the road, and a
**heading** error at the moment GPS is lost grows into one across it. Each needs its own sensor:

- **GPS velocity** comes from the Doppler shift of the satellite signals and is far more precise than
  differencing 2.5 m position fixes. The direction of that vector pins down the heading. It is lost
  together with the position, but the filter enters the outage pointing the right way.
- **Wheel speed** is never lost. Its weakness is a constant scale error of a percent or so, because
  tyre radius changes with wear and pressure. That error is the filter's 9th state: it is learned
  while GPS is available and corrected for during the outage.

| Validation drive, 5 seeds | Error when GPS returns, EKF | Aided EKF | RMS error in outage, EKF | Aided EKF |
|---|---|---|---|---|
| Pattern A (1–3 s gaps) | 1.76 m | **0.74 m** | 1.64 m | **0.72 m** |
| Pattern B (10–15 s outages) | 3.61 m | **1.38 m** | 2.63 m | **1.01 m** |
| Pattern C (30 s outages) | 5.11 m | **2.59 m** | 3.57 m | **1.55 m** |

The error when GPS returns falls by about half or more in every pattern. The filter also stays close to
consistent, with a position NEES of 1.5–2.6 against an ideal of 2.

The gain is smaller on harder data. On the five training drives, which played no part in the tuning, it
falls from 3.9 m to 1.9 m in 10–15 s outages and from 7.0 m to 4.0 m in 30 s ones (3 seeds). There
the aided filter is overconfident on the longer drives, with an average NEES of 5–8. Outages next to
a jump in the ground truth itself are left out of these numbers (see [Data](#data)).

## Does learning help?

Before adding more sensors, I tried to get the missing speed from a neural network. A small LSTM reads the
last 2 s of IMU data plus the filter's own speed, and predicts the car's velocity *with an uncertainty*.
During an outage that prediction enters the EKF as a measurement. It was trained on five other drives.

**It made the filter worse.** Every variant below starts each outage from the same EKF state:

| Validation drive, 5 seeds | Error when GPS returns, 10–15 s | 30 s | Position NEES (ideal 2), 10–15 s / 30 s |
|---|---|---|---|
| **EKF without the network** | **3.61 m** | **5.11 m** | 1.0 / 0.7 |
| LSTM, IMU + filter speed | 6.35 m | 17.70 m | 7.4 / 39.0 |
| LSTM, IMU only | 6.28 m | 6.88 m | 4.7 / 3.8 |
| LSTM, IMU + filter speed, trusted 9× less | 4.38 m | 9.89 m | 1.7 / 2.7 |

On isolated validation windows the network had looked fine, with a forward-speed error of 0.43 m/s against
0.45 m/s for its speed input, and a calibrated uncertainty. Inside the filter two things break:

- **It repeats what it is told.** Two seconds of MEMS data say little about absolute speed, so the network
  mostly passes its speed input through. Its error is 0.92–0.95 correlated with the filter's own error. A
  Kalman update assumes independent errors, so the filter takes its own mistake as confirmation and grows
  more certain of it.
- **Without that input it is too inaccurate.** The IMU-only network is off by 1.2–1.3 m/s, while the EKF's
  own forward-speed error in these outages is about 0.2 m/s. Its errors also persist from one update to
  the next (correlation 0.7–0.8), so they don't average out.

Trusting the network less only moves the result back towards the EKF without it. What helps is new
information, which is what the wheel-speed sensor in Act 3 provides. This does not show that learned
velocity cannot work: it is one small network, one training seed and half an hour of driving at 10 Hz, and
it was trained to expect a larger filter speed error (about 0.35 m/s when GPS is lost) than this drive shows.
[OdoNet](https://arxiv.org/abs/2109.03091) reports large gains from a learned speed, and also that
uncorrected IMU biases can ruin it.

```bash
pip install -e ".[train]"                            # adds PyTorch
python -m navfusion.models.evaluate_in_filter        # this table, with the networks in models/
python -m navfusion.models.train                     # retrain (--variant imu for IMU only)
```

## Method

**State.** East/north position and velocity, heading, the three IMU biases that matter in 2D, and the
wheel-speed scale error:

```math
x = \begin{bmatrix} p_x & p_y & v_x & v_y & \psi & b_{ax} & b_{ay} & b_{gz} & s_w \end{bmatrix}^\top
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
cuts the integration error over 290 s from 94 m to 14 m. The biases and the wheel scale are modelled as slow random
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
| GPS velocity *(aided)* | $`(v_x, v_y)`$ | receiver velocity | 0.1 m/s per axis | with every GPS fix |
| Wheel speed *(aided)* | $`(1 + s_w)(v_x \cos\psi + v_y \sin\psi)`$ | wheel speed | 0.2 m/s | every IMU step, also in outages |

Without the two aided measurements nothing observes $`s_w`$. It stays at zero, and the filter is exactly
the 8-state EKF of Act 2.

**Tuning.** The process noise is much larger than the simulated sensor noise (0.5 m/s² against
0.05 m/s² for acceleration), because it also has to cover what a 2D model ignores, such as road
grade and body roll. With the bare sensor noise the filter was badly overconfident, with a position
NEES of about 22 against an ideal of 2.

## Limits and next steps

- **Real aiding sensors.** The most important next step is to replace the simulated GPS velocity and wheel
  speed with recorded ones, for example from [comma2k19](https://github.com/commaai/comma2k19), which logs
  a car's CAN bus next to its GNSS receiver. Real wheels slip, and real receivers degrade before they drop out.
- **Honest uncertainty.** The aided EKF underestimates its own error on the test drives. The noise settings
  would have to be revised on training drives and then checked on new, unseen ones. Adapting them to the
  driving situation, as AI-IMU does for its constraints, is one option.
- **Standstill.** A zero-velocity update would stop the drift while the car waits, for instance in a tunnel jam.
- **Height.** The model is 2D. Ramps and parking structures need a 3D state with pitch and roll.

## Code map

| Path | What is in it |
|---|---|
| [`src/navfusion/filters/`](src/navfusion/filters) | The EKF and dead reckoning, NumPy only |
| [`src/navfusion/data/`](src/navfusion/data) | KITTI loader, WGS84 → ENU, simulated sensors and outages, integrity checks |
| [`src/navfusion/evaluation/`](src/navfusion/evaluation) | Metrics and the test-drive evaluation |
| [`src/navfusion/models/`](src/navfusion/models) | The LSTM experiment |
| [`src/navfusion/visualization/`](src/navfusion/visualization) | Every figure and the animation |
| [`dashboard/`](dashboard), [`tests/`](tests) | Streamlit app, tests on synthetic data |

## Tests

```bash
pytest          # 126 tests on synthetic data, so no KITTI download is needed
ruff check .
```

They cover the coordinate transforms (against `pymap3d`), the Jacobians (against finite differences),
covariance health, yaw wrap-around, bias and wheel-scale convergence on a synthetic circle, filter
consistency over several seeds, the metrics, and the sensor and outage simulators. The 8 LSTM tests need
PyTorch and the 7 dashboard tests need Streamlit; each group is skipped if its package is missing. GitHub
runs everything on every push, once with the light install above and once with all extras.

## Data

[KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) (Geiger et al., *Vision meets
Robotics: The KITTI Dataset*, IJRR 2013), licensed CC BY-NC-SA 3.0. Only the OXTS GPS/IMU streams of
8 drives are used: 5 for training, 1 for validation, 2 for testing.

The integrity checks look for timestamp gaps, gravity leaking into the accelerations, and jumps in the
ground truth. They found one: in training drive `2011_09_30_drive_0028` the OXTS position moves by up
to 12.7 m within a second while its velocity stays smooth. The validation and test drives are clean.

The simulated sensors are seeded, so every method sees identical noise:

![Ground truth vs simulated GPS on the validation drive](assets/gps_track_2011_09_30_drive_0018.png)

```bash
python -m navfusion.data.inspect_drive   # integrity checks for all drives + this figure
```

## References

- M. Brossard, A. Barrau, S. Bonnabel, *AI-IMU Dead-Reckoning*, IEEE T-IV 2020.
- H. Tang et al., *OdoNet: Untethered Speed Aiding for Vehicle Navigation Without Hardware Wheeled
  Odometer*, [arXiv:2109.03091](https://arxiv.org/abs/2109.03091).

## License

[MIT](LICENSE) for the code. The KITTI data keeps its own license.

"""
The CO2 model of one well-mixed room and its exact solution over one minute.

Model (C in ppm, time in hours):
    dC/dt = lam * (Cout - C) + g * o(t)

    lam  : air-change rate [1/h]
    Cout : CO2 of the incoming air [ppm]
    g    : CO2 rise while the room is occupied [ppm/h]
    o(t) : occupancy label, 0 or 1

Exact solution when o is constant over a step of length dt:
    write the equation as  dC/dt = lam * (C_eq - C),  with
        C_eq = Cout + g * o / lam     (the level the room would end up at)
    then  C - C_eq  decays exponentially:
        C(t + dt) = C_eq + (C(t) - C_eq) * exp(-lam * dt)

Convention: the occupancy label of a reading applies from that reading to
the next one (one minute, or longer if readings are missing).
"""

import numpy as np
import pandas as pd

DT_HOURS = 1 / 60    # one minute between readings, in hours
ROOM_VOLUME_M3 = 5.85 * 3.50 * 3.53     # room size from the paper: ~72 m3


def equilibrium_level(occupancy, lam, cout, g):
    """Level the room would reach if the occupancy stayed the same forever."""
    return cout + g * occupancy / lam


def step(c_now, occupancy_now, lam, cout, g, dt=DT_HOURS):
    """CO2 one step later, from the exact solution."""
    c_eq = equilibrium_level(occupancy_now, lam, cout, g)
    return c_eq + (c_now - c_eq) * np.exp(-lam * dt)


def time_steps(dates):
    """Hours from each reading to the next one (1/60, or more across a gap)."""
    hours = pd.Series(dates).diff().shift(-1).dt.total_seconds() / 3600
    return hours.fillna(DT_HOURS).to_numpy()


def simulate(c_start, occupancy, lam, cout, g, dt=DT_HOURS):
    """
    Simulate the CO2 over a whole period, starting from one measured value.

    c_start   : CO2 at the first minute [ppm]
    occupancy : array of 0/1 labels, one per minute
    dt        : step in hours, one number or one per reading (time_steps):
                the exact solution holds for any step, so gaps are no problem
    lam, cout, g can be:
      - a number (same value everywhere),
      - a 1-D array with one value per posterior draw  -> shape (n_draws,),
      - a 2-D array with one value per minute and draw -> shape (n_minutes, n_draws)
        (used when lam and g change from day to day).
    Returns the CO2 with shape (n_minutes,) or (n_minutes, n_draws).
    Only the first value of the measured CO2 is used: this is a free run.
    """
    occupancy = np.asarray(occupancy, dtype=float)
    lam, cout, g = [np.asarray(p, dtype=float) for p in (lam, cout, g)]
    dt = np.broadcast_to(np.asarray(dt, dtype=float), occupancy.shape)

    # Number of draws: the last axis of 1-D or 2-D parameters (none for plain numbers)
    draws_shape = np.broadcast_shapes(*[p.shape[-1:] for p in (lam, cout, g)])
    c = np.empty((len(occupancy),) + draws_shape)
    c[0] = c_start
    for i in range(1, len(occupancy)):
        c[i] = step(c[i - 1], occupancy[i - 1],
                    value_at(lam, i - 1), value_at(cout, i - 1), value_at(g, i - 1), dt[i - 1])
    return c


def value_at(parameter, minute):
    """The parameter at this minute: 2-D arrays change per minute, the others do not."""
    return parameter[minute] if parameter.ndim == 2 else parameter


def check_exact_solution():
    """
    Check the formula against a brute-force numerical solution
    (Euler method with a very small time step, 1000 sub-steps per minute).
    If the formula is right, the two must agree to a tiny fraction of a ppm.
    """
    lam, cout, g = 0.5, 430.0, 450.0
    occupancy = np.array([0] * 60 + [1] * 240 + [0] * 120)   # 1 h empty, 4 h in, 2 h empty

    exact = simulate(450.0, occupancy, lam, cout, g)

    n_sub = 1000
    small_dt = DT_HOURS / n_sub
    euler = np.empty(len(occupancy))
    euler[0] = c = 450.0
    for i in range(1, len(occupancy)):
        for _ in range(n_sub):
            c = c + small_dt * (lam * (cout - c) + g * occupancy[i - 1])
        euler[i] = c

    max_difference = np.max(np.abs(exact - euler))
    assert max_difference < 0.1, f"exact solution is wrong: max difference {max_difference} ppm"
    print(f"Exact solution check OK: max difference from Euler = {max_difference:.4f} ppm")

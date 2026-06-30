"""
PlastDrift with probabilistic beaching and resuspension.

Based on:
    Hinata, H., Mori, K., Ohno, K., Miyao, Y., & Kataoka, T. (2017).
    Marine Pollution Bulletin, 126, 106–117.

Execution order in OpenDrift per timestep:
    1. store_previous_variables()   → _elements_previous snapshot
    2. get_environment()            → fetch u, v, wind, land_binary_mask
    3. ** interact_with_coastline() ** → OUR beaching + freeze
    4. state_to_buffer()            → WRITES OUTPUT
    5. ** update() **               → OUR resuspension + parent physics
"""

import logging

import numpy as np
from opendrift.config import CONFIG_LEVEL_ESSENTIAL, CONFIG_LEVEL_ADVANCED
from opendrift.models.oceandrift import Lagrangian3DArray
from opendrift.models.plastdrift import PlastDrift

logger = logging.getLogger(__name__)


# ─── Custom element with 'beached' flag ──────────────────────
class PlasticBeachElement(Lagrangian3DArray):
    variables = Lagrangian3DArray.add_variables([
        ('terminal_velocity', {
            'dtype': np.float32,
            'units': 'm/s',
            'level': CONFIG_LEVEL_ESSENTIAL,
            'description': 'Positive value means rising particles (positive buoyancy)',
            'default': -0.01,
        }),
        ('particle_state', {
            'dtype': np.int32,
            'units': '1',
            'default': 0,
            'description': 'Particle state: 0=floating, 1=beached, 2=sedimented',
            'seed': False,
        }),
        ('h_bf', {
            'dtype': np.float32,
            'units': 'm',
            'default': 0.0,
            'description': 'Biofilm thickness on particle surface',
            'seed': False,
        }),
        ('rho_plastic', {
            'dtype': np.float32,
            'units': 'kg/m3',
            'default': 950.0,
            'description': 'Virgin plastic density (before biofouling)',
            'seed': True,   # permet une distribution à l'initialisation
        }),
        ('radius', {
            'dtype': np.float32,
            'units': 'm',
            'default': 1e-3,
            'description': 'Particle radius R_p',
            'seed': True,
        }),
        ('time_beached', {
            'dtype': np.float32,
            'units': 's',
            'default': 0.0,
            'description': 'Cumulative time spent beached',
            'seed': False,
        }),
        ('T_s_individual', {
            'dtype': np.float32,
            'units': 's',
            'default': 0.0,
            'description': 'Individual sedimentation half-life drawn from Gaussian',
            'seed': False,
        }),
    ])


class PlastDriftProb2(PlastDrift):
    """
    PlastDrift with probabilistic beaching/resuspension (Hinata et al. 2017).

    Key insight: OpenDrift writes output AFTER interact_with_coastline()
    but BEFORE update(). Therefore:
      - interact_with_coastline(): probabilistic beaching AND freeze
        (restore beached positions that were moved by advection)
      - update(): resuspension only, then call super().update()
        for floating particles only
    """

    ElementType = PlasticBeachElement

    # Override fallback depth: 400m (continental shelf) instead of 10000m from PlastDrift.
    # Prevents false sedimentation when particles exit the reader domain.
    required_variables = {
        **{k: v for k, v in PlastDrift.required_variables.items()
           if k != 'sea_floor_depth_below_sea_level'},
        'sea_floor_depth_below_sea_level': {'fallback': 400},
    }

    DEFAULT_BEACHING_HALFLIFE_S = 24.0 * 3600.0       # 2 hours
    DEFAULT_RESUSPENSION_HALFLIFE_S = 46.0 * 86400.0  # 46 days
    DEFAULT_SEDIMENTATION_HALFLIFE_S = 7* 86400.0 
    DEFAULT_SEDIMENTATION_HALFLIFE_STD = 2.5   * 86400.0   # std  → ~95% in [2–12 d]
    DEFAULT_PERMANENT_BEACHING_DAYS = 80.0  
    DEFAULT_PERMANENT_BEACHING_SECONDS= DEFAULT_PERMANENT_BEACHING_DAYS * 86400.0      # after this → no resuspension
    DEFAULT_DEACTIVATION_FRACTION = 0.8
    DEFAULT_H_MAX = 100e-6       # 100 µm
    DEFAULT_T_SAT = 30 * 86400.0 # 30 days
    DEFAULT_RHO_BF = 1388.0      # kg/m³ (algues)
    DEFAULT_RHO_WATER = 1025.0   # kg/m³
    DEFAULT_MU = 1.5e-3            # Pa·s

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Storage for last-known ocean positions (for resuspension nudge)
        # PID-keyed dicts — survive deactivation-driven array resizing.
        # Stores last known open-ocean position per particle.
        self._ocean_positions = {}   # pid → (lon, lat)

        # Storage for beached positions — saved BEFORE advection,
        # keyed by particle ID so it survives deactivation
        self._beached_positions = {}   # pid → (lon, lat, z)

        self._add_config({
            'beaching:beaching_halflife_seconds': {
                'type': 'float',
                'default': self.DEFAULT_BEACHING_HALFLIFE_S,
                'min': 1.0,
                'max': 1e9,
                'units': 'seconds',
                'description': 'Half-life for beaching probability',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'beaching:resuspension_halflife_seconds': {
                'type': 'float',
                'default': self.DEFAULT_RESUSPENSION_HALFLIFE_S,
                'min': 1.0,
                'max': 1e12,
                'units': 'seconds',
                'description': 'Half-life for resuspension probability',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'beaching:permanent_beaching_seconds': {
                'type': 'float',
                'default': self.DEFAULT_PERMANENT_BEACHING_SECONDS,
                'min': 0.0, 'max': 1e12, 'units': 'seconds',
                'description': 'Time after which beached particles can no longer resuspend',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'simulation:deactivation_fraction': {
                'type': 'float',
                'default': self.DEFAULT_DEACTIVATION_FRACTION,
                'min': 0.0, 'max': 1.0, 'units': '1',
                'description': 'Stop simulation when this fraction of particles is deactivated',
                'level': CONFIG_LEVEL_ADVANCED,
            },
        
            # ── AJOUTER CES CONFIGS BIOFOULING ──
            'biofouling:h_max': {
                'type': 'float',
                'default': self.DEFAULT_H_MAX,
                'min': 1e-9,
                'max': 1e-3,
                'units': 'm',
                'description': 'Maximum biofilm thickness',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'biofouling:T_sat': {
                'type': 'float', 
                'default': self.DEFAULT_T_SAT,
                'min': 3600.0,
                'max': 1e8,
                'units': 'seconds',
                'description': 'Biofilm growth saturation time',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'biofouling:rho_bf': {
                'type': 'float',
                'default': self.DEFAULT_RHO_BF, 
                'min': 1000.0,
                'max': 3000.0,
                'units': 'kg/m3',
                'description': 'Biofilm density',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'sedimentation:sedimentation_halflife_seconds': {
                'type': 'float',
                'default': self.DEFAULT_SEDIMENTATION_HALFLIFE_S,
                'min': 1.0,
                'max': 1e12,
                'units': 'seconds',
                'description': 'Half-life for sedimentation when particle reaches seafloor',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'sedimentation:sedimentation_halflife_std_seconds': {
                'type': 'float',
                'default': self.DEFAULT_SEDIMENTATION_HALFLIFE_STD,
                'min': 0.0, 'max': 1e12, 'units': 'seconds',
                'description': 'Std of Gaussian distribution for sedimentation half-life',
                'level': CONFIG_LEVEL_ADVANCED,
            },
            'sedimentation:enabled': {
                'type': 'bool',
                'default': True,
                'description': 'Enable seafloor sedimentation',
                'level': CONFIG_LEVEL_ADVANCED,
            },
    
        })

        # Force "previous" coastline mode — we handle beaching ourselves
        self.set_config('general:coastline_action', 'previous')
        self.set_config('drift:vertical_mixing', True)
        self.set_config('vertical_mixing:mixingmodel', 'randomwalk2')
        

    # ─── Helpers ──────────────────────────────────────────────

    @staticmethod
    def _prob_from_halflife(halflife_s, dt_s):
        """Probability of transition in one timestep dt given half-life."""
        if halflife_s <= 0:
            return 1.0
        return 1.0 - np.exp(-np.log(2) * dt_s / halflife_s)

    def _save_beached_positions(self):
        """
        Called at the START of each timestep (before advection)
        via prepare_run or a hook. We save beached positions keyed by ID.
        """
        i_beached = np.where(self.elements.particle_state == 1)[0]
        for i in i_beached:
            pid = int(self.elements.ID[i])
            self._beached_positions[pid] = (
                float(self.elements.lon[i]),
                float(self.elements.lat[i]),
                float(self.elements.z[i]),
            )
   
    def seed_elements(self, *args, **kwargs):
        """Individual T_s assigned lazily in update()."""
        super().seed_elements(*args, **kwargs)
        # T_s_individual will be assigned on first update() call

    def _assign_individual_Ts(self):
        """Assign T_s only to particles that don't have one yet (T_s_individual == 0)."""
        needs_ts = np.where(self.elements.T_s_individual == 0.0)[0]
        if len(needs_ts) == 0:
            return

        mu  = self.get_config('sedimentation:sedimentation_halflife_seconds')
        std = self.get_config('sedimentation:sedimentation_halflife_std_seconds')
        T_s_draw = np.random.normal(mu, std, len(needs_ts))
        T_s_draw = np.clip(T_s_draw, 2 * 86400.0, 12 * 86400.0)
        self.elements.T_s_individual[needs_ts] = T_s_draw

        if len(needs_ts) > 0:
            logger.debug(f"Assigned T_s to {len(needs_ts)} new particles: "
                         f"mean={T_s_draw.mean()/86400:.1f}d  "
                         f"std={T_s_draw.std()/86400:.1f}d  "
                         f"min={T_s_draw.min()/86400:.1f}d  "
                         f"max={T_s_draw.max()/86400:.1f}d")

    def _restore_beached_positions(self):
        """
        Restore all beached particles to their saved positions.
        Uses ID-based matching (survives deactivation/reindexing).
        Returns number of particles restored.
        """
        if not self._beached_positions:
            return 0

        n_restored = 0
        current_ids = self.elements.ID
        for i in range(len(current_ids)):
            pid = int(current_ids[i])
            if pid in self._beached_positions and self.elements.particle_state[i] == 1:
                lon_s, lat_s, z_s = self._beached_positions[pid]
                self.elements.lon[i] = lon_s
                self.elements.lat[i] = lat_s
                self.elements.z[i] = z_s
                n_restored += 1
        return n_restored

    def _update_ocean_positions(self):
        """Save last-known ocean position for all floating particles (PID-keyed).

        CRITICAL: only records particles that are currently in the OCEAN
        (land_binary_mask == 0).  If a particle was just advected onto land,
        its current lon/lat is a land coordinate — we must NOT overwrite the
        dict with it, so that the last *true* ocean position is preserved for
        use in bounce and resuspension.
        """
        on_land = np.zeros(len(self.elements.lon), dtype=bool)
        if (hasattr(self.environment, 'land_binary_mask') and
                self.environment.land_binary_mask is not None and
                len(self.environment.land_binary_mask) == len(self.elements.lon)):
            on_land = (self.environment.land_binary_mask == 1)

        i_floating = np.where(self.elements.particle_state == 0)[0]
        for i in i_floating:
            if not on_land[i]:   # ← skip particles currently on land
                pid = int(self.elements.ID[i])
                self._ocean_positions[pid] = (
                    float(self.elements.lon[i]),
                    float(self.elements.lat[i]),
                )

    def _place_in_ocean(self, indices):
        """Move particles at `indices` from land back to nearest ocean point."""
        lon_land  = self.elements.lon[indices].copy()
        lat_land  = self.elements.lat[indices].copy()

        # Look up last-known ocean position by PID.
        # _update_ocean_positions() skips land positions, so this dict always
        # holds a true ocean coordinate — safe to use as walk direction AND
        # as a direct fallback if the walk fails.
        MAX_HINT_DEG = 1.5   # ~150 km sanity check
        d_lon_n = np.full(len(indices), 0.001)   # default: nudge east
        d_lat_n = np.zeros(len(indices))
        stored_ocean_lon = np.full(len(indices), np.nan)
        stored_ocean_lat = np.full(len(indices), np.nan)
        for k, i in enumerate(indices):
            pid = int(self.elements.ID[i])
            if pid in self._ocean_positions:
                stored_lon, stored_lat = self._ocean_positions[pid]
                d_lon = stored_lon - lon_land[k]
                d_lat = stored_lat - lat_land[k]
                dist  = np.sqrt(d_lon**2 + d_lat**2)
                if 1e-10 < dist < MAX_HINT_DEG:
                    d_lon_n[k] = d_lon / dist
                    d_lat_n[k] = d_lat / dist
                    stored_ocean_lon[k] = stored_lon
                    stored_ocean_lat[k] = stored_lat

        step_deg = 0.005   # ~100 m
        max_steps = 20
        placed = np.zeros(len(indices), dtype=bool)

        for step in range(1, max_steps + 1):
            if placed.all():
                break
            todo = np.where(~placed)[0]
            test_lon = lon_land[todo] + step * step_deg * d_lon_n[todo]
            test_lat = lat_land[todo] + step * step_deg * d_lat_n[todo]
            try:
                env, _, _ = self.env.get_environment(
                    ['land_binary_mask'], self.time,
                    test_lon, test_lat,
                    np.zeros(len(todo)), None,
                )
                is_ocean = env['land_binary_mask'] == 0
                found = todo[is_ocean]
                self.elements.lon[indices[found]] = test_lon[is_ocean]
                self.elements.lat[indices[found]] = test_lat[is_ocean]
                placed[found] = True
            except Exception:
                continue

        # Fallback: teleport directly to the stored ocean position.
        # This is safe because _update_ocean_positions() now skips land positions,
        # guaranteeing that _ocean_positions always holds a true ocean coordinate.
        # If no stored position exists (< MAX_HINT_DEG check failed), re-beach.
        still_stuck = np.where(~placed)[0]
        if len(still_stuck) > 0:
            for k in still_stuck:
                if np.isfinite(stored_ocean_lon[k]):
                    self.elements.lon[indices[k]] = stored_ocean_lon[k]
                    self.elements.lat[indices[k]] = stored_ocean_lat[k]
                else:
                    # No valid stored ocean position — re-beach the particle
                    self.elements.particle_state[indices[k]] = 1
                    self.elements.time_beached[indices[k]] = 0.0
                    pid = int(self.elements.ID[indices[k]])
                    self._beached_positions[pid] = (
                        float(self.elements.lon[indices[k]]),
                        float(self.elements.lat[indices[k]]),
                        float(self.elements.z[indices[k]]),
                    )
                    logger.debug(
                        f"_place_in_ocean: pid {pid} has no stored ocean position "
                        f"— re-beaching"
                    )

    # ─── interact_with_coastline ─────────────────────────────
    # Called AFTER advection, BEFORE output is written.
    # This is where we:
    #   1. Restore beached particles to pre-advection positions (FREEZE)
    #   2. Handle newly-landed floating particles (probabilistic beaching)
    #   3. Save beached positions for next timestep
    def _update_biofouling(self):
        """
    Grow biofilm on floating particles and recompute terminal_velocity.
    Called inside update(), before parent physics.
    Only affects floating (non-beached) particles.
    """
        i_float = np.where(self.elements.particle_state == 0)[0]
        if len(i_float) == 0:
            return

        dt_s   = np.abs(self.time_step.total_seconds())
        h_max  = self.get_config('biofouling:h_max')
        T_sat  = self.get_config('biofouling:T_sat')
        rho_bf = self.get_config('biofouling:rho_bf')

        h  = self.elements.h_bf[i_float]
        Rp = self.elements.radius[i_float]
        rho_p = self.elements.rho_plastic[i_float]

        # ── Équation 2 : croissance, solution exacte sur dt ──
        h_new = h_max - (h_max - h) * np.exp(-dt_s / T_sat)
        self.elements.h_bf[i_float] = h_new

        # ── Équation 1 : densité effective ──
        rho_mp = (Rp**3 / (Rp +h_new)**3) * (rho_p - rho_bf) + rho_bf

        # ── Recalcul de terminal_velocity ──
        # Stokes : w = (2/9) * g * R_eff^2 * (rho_eau - rho_mp) / mu
        # Signe + = monte (flottant), signe - = coule (dense)
        rho_water = 1025.0   # ou depuis self.environment si dispo
        mu = 1e-3            # viscosité dynamique eau de mer ~20°C
        g = 9.81
        R_eff = Rp + h_new

        w_stokes = (2.0 / 9.0) * g * R_eff**2 * (rho_water - rho_mp) / mu
        self.elements.terminal_velocity[i_float] = w_stokes
    def interact_with_coastline(self, final=False):
        """
        Execution point: after advection, before output.

        Step 0: Record current floating positions BEFORE any beaching
                (critical: ensures newly released particles with recycled PIDs
                overwrite any stale _ocean_positions entry from the old particle)
        Step A: Restore all beached particles (undo advection drift)
        Step B: Detect floating particles that crossed onto land
        Step C: Probabilistic beaching for those newly-on-land particles
        Step D: Save beached positions for next timestep
        """

        # ── Step 0: Record all FLOATING positions NOW (pre-beaching) ──
        # Must run FIRST so newly released particles (with possibly recycled PIDs)
        # overwrite any stale _ocean_positions entry before they could be beached.
        self._update_ocean_positions()

        # ── Step A: FREEZE — restore beached particles ──
        n_restored = self._restore_beached_positions()
        if n_restored > 0:
            logger.debug(f"Froze {n_restored} beached particles")

        # ── Step B: Detect floating particles now on land ──
        # We need land_binary_mask. It's in self.environment if
        # already fetched by get_environment().
        on_land_mask = np.zeros(len(self.elements.lon), dtype=bool)

        if hasattr(self.environment, 'land_binary_mask') and \
           self.environment.land_binary_mask is not None and \
           len(self.environment.land_binary_mask) == len(self.elements.lon):
            on_land_mask = (self.environment.land_binary_mask == 1)
        elif hasattr(self, '_elements_previous') and self._elements_previous is not None:
            # Fallback: call parent's interact_with_coastline to detect land
            # But we handle it ourselves below
            pass

        # Only consider currently FLOATING particles that are on land
        i_floating_on_land = np.where(
            (self.elements.particle_state == 0) & on_land_mask
        )[0]

        # ── Step C: Probabilistic beaching ──
        if len(i_floating_on_land) > 0:
            dt_s = np.abs(self.time_step.total_seconds())
            T_b = self.get_config("beaching:beaching_halflife_seconds")
            p_beach = self._prob_from_halflife(T_b, dt_s)

            rand = np.random.random(len(i_floating_on_land))
            strand_mask = rand < p_beach
            i_strand = i_floating_on_land[strand_mask]
            i_bounce = i_floating_on_land[~strand_mask]

            # BEACH: keep on land, mark beached
            if len(i_strand) > 0:
                self.elements.particle_state[i_strand] = 1
                # Clear land mask so OpenDrift doesn't also try to move them
                self.environment.land_binary_mask[i_strand] = 0

                # _ocean_positions was already updated in Step 0 (pre-beaching)
                # for all floating particles, including newly released ones with
                # recycled PIDs.  Do NOT use _elements_previous here: for new
                # particles, that array slot still holds the old deactivated
                # particle's coordinates (global positions → teleportation).

                logger.debug(
                    f'Beached {len(i_strand)}/{len(i_floating_on_land)} '
                    f'(p={p_beach:.4f}, T_b={T_b/3600:.1f}h)'
                )

            # BOUNCE: restore to last known OCEAN position (PID-keyed dict).
            # We deliberately avoid _elements_previous here: its array indices
            # are NOT stable across deactivation events — after any particle is
            # deactivated and the array is compacted, index i in the current
            # array may correspond to a DIFFERENT particle in _elements_previous,
            # producing massive teleportation (lon=44, lon=179, etc.).
            # _ocean_positions[pid] always holds a true ocean coordinate because
            # _update_ocean_positions() skips land positions.
            if len(i_bounce) > 0:
                for i in i_bounce:
                    pid = int(self.elements.ID[i])
                    if pid in self._ocean_positions:
                        self.elements.lon[i] = self._ocean_positions[pid][0]
                        self.elements.lat[i] = self._ocean_positions[pid][1]
                    # else: no known ocean position yet (particle just seeded and
                    # immediately hit land) — leave it on land; next timestep's
                    # interact_with_coastline will beach it properly.
                self.environment.land_binary_mask[i_bounce] = 0

                logger.debug(
                    f'Bounced {len(i_bounce)}/{len(i_floating_on_land)} back to water'
                )

        # ── Step D: Save beached positions ──
        # (floating positions already recorded in Step 0)

        # Save ALL current beached positions for next timestep's freeze
        self._beached_positions.clear()
        i_beached = np.where(self.elements.particle_state == 1)[0]
        for i in i_beached:
            pid = int(self.elements.ID[i])
            self._beached_positions[pid] = (
                float(self.elements.lon[i]),
                float(self.elements.lat[i]),
                float(self.elements.z[i]),
            )

        # Clean dead particles from both dicts (prevents PID-reuse teleportation bug)
        active_ids = set(int(x) for x in self.elements.ID)
        dead_pids = [pid for pid in self._beached_positions if pid not in active_ids]
        for pid in dead_pids:
            del self._beached_positions[pid]
        dead_pids = [pid for pid in self._ocean_positions if pid not in active_ids]
        for pid in dead_pids:
            del self._ocean_positions[pid]
    def _interact_with_seafloor(self):
        """
        Check if floating particles have reached the seafloor.
        Apply probabilistic sedimentation and deactivate if so.
        """
        if not self.get_config('sedimentation:enabled'):
            return
        seafloor_depth = getattr(self.environment, 'sea_floor_depth_below_sea_level', None)
        if seafloor_depth is None:
            return

        # ← ignorer les valeurs invalides
        #valid_seafloor = np.isfinite(seafloor_depth) & (np.abs(seafloor_depth) > 1.0)
        valid_seafloor = np.isfinite(seafloor_depth) & (np.abs(seafloor_depth) > 1.0) & (seafloor_depth < 9000.0)
        if not np.any(valid_seafloor):
            return

        z = self.elements.z
        tolerance = np.maximum(np.abs(seafloor_depth) * 0.05, 0.5)

        at_bottom = (
            (self.elements.particle_state == 0) &
            valid_seafloor &                          # ← seulement si fond valide
            (z <= -np.abs(seafloor_depth) + tolerance)
        )
        i_bottom = np.where(at_bottom)[0]
        if len(i_bottom) == 0:
            return

        dt_s = np.abs(self.time_step.total_seconds())
        # Per-particle T_s (Gaussian draw done at seed time)
        T_s_per_particle = self.elements.T_s_individual[i_bottom]
        # Fallback if not yet assigned (e.g. first step)
        T_s_per_particle = np.where(
            T_s_per_particle > 0,
            T_s_per_particle,
            self.get_config('sedimentation:sedimentation_halflife_seconds')
        )

        p_sediment = 1.0 - np.exp(-np.log(2) * dt_s / T_s_per_particle)

        rand       = np.random.random(len(i_bottom))
        i_sediment = i_bottom[rand < p_sediment]

        if len(i_sediment) > 0:
            self.elements.particle_state[i_sediment] = 2
            mask = np.zeros(len(self.elements.particle_state), dtype=bool)
            mask[i_sediment] = True
            self.deactivate_elements(mask, reason='sedimented')
            logger.debug(
                f"Sedimented & deactivated {len(i_sediment)} particles "
                f"(p={p_sediment.mean():.4f}, T_s={T_s_per_particle.mean()/86400:.1f}d)"
            )
    # ─── update ──────────────────────────────────────────────
    # Called AFTER output is written.
    # We handle resuspension here, then run parent physics
    # but skip beached particles.

    def update(self):
        dt_s = np.abs(self.time_step.total_seconds())
        self._assign_individual_Ts()
        # ── 0. Stop simulation if deactivation_fraction reached ──
        
        n_total       = self.num_elements_total()
        n_deactivated = self.num_elements_deactivated()
        frac          = self.get_config('simulation:deactivation_fraction')

        if n_total > 0 and (n_deactivated / n_total) >= frac:
            logger.info(
                f"Stopping: {n_deactivated}/{n_total} "
                f"({n_deactivated/n_total*100:.1f}%) deactivated ≥ {frac*100:.0f}%"
            )
            # Mask must match num_elements_active(), not total
            mask = self.elements.status >= 0   # all currently active
            self.deactivate_elements(mask, reason='simulation_threshold_reached'
                                     )
            logger.debug(f"Deactivation check: {n_deactivated}/{n_total} = "
                     f"{n_deactivated/n_total*100:.1f}% (threshold={frac*100:.0f}%)")
            return
        # ── 1. Accumulate time_beached for currently beached particles ──
        i_beached = np.where(self.elements.particle_state == 1)[0]
        if len(i_beached) > 0:
            self.elements.time_beached[i_beached] += dt_s
        # ── 2. Resuspension (only particles below permanent threshold) ──
        T_perm = self.get_config('beaching:permanent_beaching_seconds')
        i_resuspendable = np.where(
            (self.elements.particle_state == 1) &
            (self.elements.time_beached < T_perm)
        )[0]

        if len(i_resuspendable) > 0:
            T_r         = self.get_config("beaching:resuspension_halflife_seconds")
            p_resuspend = self._prob_from_halflife(T_r, dt_s)
            rand        = np.random.random(len(i_resuspendable))
            i_refloat   = i_resuspendable[rand < p_resuspend]

            if len(i_refloat) > 0:
                self.elements.particle_state[i_refloat]       = 0
                self.elements.z[i_refloat]             = 0.0
                self.elements.time_beached[i_refloat]  = 0.0   # reset counter
                self.elements.h_bf[i_refloat]          = 0.0   # ← reset biofilm

                for i in i_refloat:
                    pid = int(self.elements.ID[i])
                    self._beached_positions.pop(pid, None)

                self._place_in_ocean(i_refloat)
                logger.debug(
                    f"Resuspended {len(i_refloat)} particles "
                    f"(biofilm reset, p={p_resuspend:.6f})"
                )
        n_permanent = np.sum(
            (self.elements.particle_state == 1) &
            (self.elements.time_beached >= T_perm)
        )
        if n_permanent > 0:
            logger.debug(f"{n_permanent} particles permanently beached "
                         f"(>{T_perm/86400:.0f}d on shore)")

        # ── Deactivate permanently beached particles ──
        mask_permanent = (
            (self.elements.particle_state == 1) &
            (self.elements.time_beached >= T_perm)
        )
        if np.any(mask_permanent):
            logger.info(f"Deactivating {np.sum(mask_permanent)} permanently beached particles")
            self.deactivate_elements(mask_permanent, reason='permanently_beached')

        if n_permanent > 0:
            logger.debug(f"{n_permanent} particles permanently beached "
                         f"(>{T_perm/86400:.0f}d on shore)")

        
        

        

        # ── 5. Biofouling (floating only) ──
        self._update_biofouling()

        # ── 6. Parent physics ──
        super().update()
         # ── 3. Sedimentation ──
        self._interact_with_seafloor()


        # ── 7. Post-super z reset ──
        mask_beached = self.elements.particle_state == 1
        if np.any(mask_beached):
            self.elements.z[mask_beached]                = 0.0
            self.elements.terminal_velocity[mask_beached] = 0.0  
        
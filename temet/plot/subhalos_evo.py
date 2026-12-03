"""
Generalized plots following group catalog objects (i.e. subhalos) through time (i.e. for zooms).
"""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import is_color_like, to_rgb
from scipy.signal import savgol_filter

from ..plot.config import colors, figsize, linestyles, lw, markers, sKn, sKo
from ..plot.util import _finish_plot, colored_line
from ..util.helper import cache, closest, logZeroNaN, running_median
from ..util.simParams import simParams


def _add_legends(ax, hInds, res, variants, colors, lineplot=False):
    """Plot helper to add two legends: one showing hInds (color), one showing res/variants (symbols and markersizes)."""
    locs = ["upper left", "lower right"]
    if r"1/2,\star" in ax.get_ylabel():
        locs = locs[::-1]

    # legend one
    handles, labels = ax.get_legend_handles_labels()

    if len(hInds) == 1 and lineplot:
        # if we have only one halo, vary the linestyle by variant or res (for e.g. quant lines vs redshift)
        if len(variants) > 1 and len(res) == 1:
            for i, variant in enumerate(variants):
                handles.append(plt.Line2D([0], [0], color=colors[i], ls=linestyles[0]))
                labels.append("h%d_L%d_%s" % (hInds[0], res[0], variant))
        if len(res) > 1 and len(variants) == 1:
            for i, r in enumerate(res):
                handles.append(plt.Line2D([0], [0], color=colors[i], ls=linestyles[0]))
                # labels.append("h%d_L%d_%s" % (hInds[0], r, variants[0]))
                labels.append("h%d_L%d" % (hInds[0], r))
        if len(res) > 1 and len(variants) > 1:
            for i, r in enumerate(res):
                handles.append(plt.Line2D([0], [0], color=colors[i], ls="-"))
                labels.append("h%d_L%d" % (hInds[0], r))
            for i, variant in enumerate(variants):
                handles.append(plt.Line2D([0], [0], color="black", ls=linestyles[i]))
                labels.append("%s" % variant)
    else:
        for hInd in hInds:
            # color by hInd
            c = colors[hInds.index(hInd)]

            handles.append(plt.Line2D([0], [0], color=c, ls="-"))
            labels.append("h%d" % hInd)

    legend = ax.legend(handles, labels, loc=locs[0], ncols=np.min([3, len(variants)]))
    ax.add_artist(legend)

    if len(hInds) == 1 and lineplot:
        return

    # legend two
    handles = []
    labels = []

    for variant in variants:
        for r in res:
            # marker set by variant
            marker = markers[variants.index(variant)]
            ms = (r - 10) * 2.5 + 4
            if ax.get_figure().get_size_inches()[0] < figsize[0]:  # sizefac < 1
                ms -= 6

            handles.append(plt.Line2D([0], [0], color="black", lw=0, marker=marker, ms=ms))
            if len(variants) == 1:
                labels.append("L%d" % r)
            else:
                labels.append("L%d_%s" % (r, variant))

    legend2 = ax.legend(handles, labels, loc=locs[1], ncols=np.min([2, len(variants)]))
    ax.add_artist(legend2)


def _add_legends_simple(
    ax, hInds, res, variants, colors, lineplot=False, locs=None, ncols=None, fill=True, haloInd=None
):
    """Plot helper to add two legends: one showing simulations i.e. hInds (colored markers), one showing other/obs.

    This is a simplified version of _add_legends, for e.g. scatter2d where we do not want to differentiate by
    resolution or variant (assuming all are the same).
    """
    legParams = {}
    if fill:
        legParams = {"frameon": 1, "framealpha": 0.7, "fancybox": False}  # add white background

    if locs is None:
        locs = ["upper left", "lower right"]

    # legend one: remove simulations
    handles, labels = ax.get_legend_handles_labels()

    if ncols is None:
        ncols_first = np.min([3, len(variants)])  # at most three

        ncols_second = np.min([2, len(variants)])  # at most two
        if lineplot and "Redshift" in ax.get_xlabel():
            ncols_second = np.max([2, ncols_second])  # at least two
        if ax.bbox.size[0] < 700:  # sizefac <= 0.8
            ncols_second = np.max([2, ncols_second])  # at least two
        if len(hInds) > 8:
            ncols_second = np.max([2, ncols_second])  # at least two
        ncols = [ncols_first, ncols_second]  # second index

    legend = ax.legend(handles, labels, loc=locs[0], ncols=ncols[0], **legParams)
    ax.add_artist(legend)

    # legend two
    handles = []
    labels = []

    for hInd in hInds:
        # color by hInd
        c = colors[hInds.index(hInd)]

        if lineplot:
            handles.append(plt.Line2D([0], [0], color=c, lw=lw))
        else:
            marker = markers[0]
            handles.append(plt.Line2D([0], [0], color=c, lw=0, marker=marker, ms=12))

        labels.append("h%d" % hInd)
        if haloInd is not None and haloInd >= 0:
            labels[-1] += chr(ord("a") + haloInd)  # 0->a, 1->b, and so on

    legend2 = ax.legend(handles, labels, loc=locs[1], ncols=ncols[1], **legParams)
    ax.add_artist(legend2)


def scatter2d(
    sims: list[simParams],
    xQuant: str,
    yQuant: str,
    cQuant: str = None,
    xlim: list[float] = None,
    ylim: list[float] = None,
    clim: list[float] = None,
    vs_sim: str = "TNG50-1",
    tracks: bool = True,
    median: bool = False,
    parents: bool = True,
    sizefac: float = 1.0,
    markerstyle: dict = None,
    legend: str = "dev",
    legend_locs: list[str] = None,
    legend_ncols: list[int] = None,
    legend_fill: bool = True,
    verbose: bool = False,
    f_selection: Callable = None,
    f_pre: Callable = None,
    f_post: Callable = None,
    saveFilename: str = None,
):
    """Scatterplot between two quantities, optionally including time evolution tracks through this plane.

    Designed for comparison between many zoom runs, including the target subhalo(s) from each.

    Args:
      sims: list of simulation objects to compare.
      xQuant: name of quantity to plot on the x-axis.
      yQuant: name of quantity to plot on the y-axis.
      cQuant: if not None, then the name of a quantity to use for coloring the points. Otherwise, color by zoom hInd.
      xlim: if not None, 2-tuple overriding default x-axis limits.
      ylim: if not None, 2-tuple overriding default y-axis limits.
      clim: if not None, 2-tuple overriding default color limits (if cQuant is not None).
      vs_sim: if not None, then the name of another simulation to compare against e.g. "TNG50-1".
      tracks: if True, plot tracks of individual galaxies. If False, only plot final redshift values.
        if 'all', then show all snapshots (not the default dz=0.2 spacing). If a float, use this as dz.
      median: if True, plot the running median of the full collection of zoom points. If float, specifies binsize.
      parents: if True, plot the original halos from the parent box for comparison.
      legend : either 'dev' (default),  'simple', or 'none', to determine how legend(s) are shown.
      legend_locs: if not None, a list of two strings indicating the locations of the two legends.
      legend_ncols: if not None, a list of two integers indicating the number of columns for the two legends.
      legend_fill: if True, fill the legend background with a white box (default). If False, no background.
      verbose: if True, print warnings about points that are out of bounds or NaN, and how they are handled.
      sizefac: multiplier on figure size, can be scalar or 2-tuple.
      markerstyle: if not None, a dictionary of keyword arguments to pass to the scatter plot for all points.
        If None, use default (automatic) choice of size and type (by resolution, variant, and non-primary halo status).
      f_selection (function): if not None, this 'custom' function hook is called to determine which
        subhalo IDs to plot for each sim. It must accept a single argument: the simulation object,
        and return a list of subhalo IDs to plot. If None, defaults to sim.zoomSubhaloID only.
      f_pre (function): if not None, this 'custom' function hook is called just before plotting.
        It must accept two arguments: the figure axis, and a list of simulation objects)
      f_post (function): if not None, this 'custom' function hook is called just after plotting.
        It must accept two arguments (the figure axis, and a list of simulation objects), and **kwargs (x and y).
      saveFilename (str): name (and extension, setting format) of output plot. Automatic if None.
    """
    # currently assume all sims have the same parent
    rng = np.random.default_rng(424242)
    sim_parent = sims[-1].sP_parent.copy()

    # show relation/values from the parent box at the same redshift as selected for the zooms
    sim_parent.setRedshift(sims[-1].redshift)

    for sim in sims:
        assert sim.sP_parent.simName == sim_parent.simName, "All sims must have the same parent box."

    # unique list of included halo IDs, resolutions, and variants
    hInds = sorted({sim.hInd for sim in sims})
    res = sorted({sim.res for sim in sims})
    variants = sorted({sim.variant for sim in sims})

    # get metadata
    _, xlabel, xMinMax, xLog = sims[0].simSubhaloQuantity(xQuant)
    _, ylabel, yMinMax, yLog = sims[0].simSubhaloQuantity(yQuant)

    if xlim is not None:
        xMinMax = xlim
    if ylim is not None:
        yMinMax = ylim
    if cQuant is not None:
        _, clabel, cMinMax, cLog = sims[0].simSubhaloQuantity(cQuant)
        if clim is not None:
            assert clim[0] < clim[1], "Otherwise colorbar is flipped."
            cMinMax = clim

    # start plot
    fig, ax = plt.subplots(figsize=figsize * np.array(sizefac))

    ax.set_rasterization_zorder(-10)  # elements below z=-10 are rasterized (can set in markerstyle)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(xMinMax)
    ax.set_ylim(yMinMax)

    # load: parent box relation (and also field metadata)
    sim_parent_relation = sim_parent

    if vs_sim is not None:
        sim_parent_relation = simParams(run=vs_sim, redshift=sim_parent.redshift)

        parent_xvals = sim_parent_relation.subhalos(xQuant)
        if xLog:
            parent_xvals = logZeroNaN(parent_xvals)

        parent_yvals = sim_parent_relation.subhalos(yQuant)
        if yLog:
            parent_yvals = logZeroNaN(parent_yvals)

        parent_cen = sim_parent_relation.subhalos("cen_flag")
        w = np.where(parent_cen == 1)

        binsize = 0.05
        if isinstance(median, float):
            binsize = median
        xm, ym, _, pm = running_median(parent_xvals[w], parent_yvals[w], binSize=binsize, percs=[5, 16, 50, 84, 95])

        # mass threshold
        if "mhalo" in xQuant:
            # mhalo_min = sim_parent_relation.units.codeMassToLogMsun(sim_parent_relation.dmParticleMass * 100)
            mhalo_min = 9.0
            w = np.where(xm >= mhalo_min)[0]
            xm = xm[w]
            ym = ym[w]
            pm = pm[:, w]

        if "mstar" in xQuant:
            mstar_min = 5.5
            w = np.where(xm >= mstar_min)[0]
            xm = xm[w]
            ym = ym[w]
            pm = pm[:, w]

        # parent box relation
        pm = savgol_filter(pm, sKn, sKo, axis=1)

        if xQuant in ["mstar_log", "mstar2_log"]:
            # restrict to mstar > 1*baryon mass resolution to avoid resolution effects
            mstar_min = sim_parent_relation.units.codeMassToLogMsun(sim_parent_relation.targetGasMass * 1)
            w = np.where(xm >= mstar_min)[0]
            xm = xm[w]
            ym = ym[w]
            pm = pm[:, w]

        ax.fill_between(xm, pm[0, :], pm[-1, :], color="#aaa", alpha=0.2)
        ax.fill_between(xm, pm[1, :], pm[-2, :], color="#aaa", alpha=0.4)
        ax.plot(xm, ym, color="#aaa", lw=lw * 1.5, alpha=1.0, label=sim_parent_relation)

    if f_pre is not None:
        f_pre(ax, sims)

    x = []
    y = []

    # individual zoom runs
    for _i, sim in enumerate(sims):
        # load
        xvals = sim.subhalos(xQuant)
        yvals = sim.subhalos(yQuant)

        if xLog:
            xvals = logZeroNaN(xvals)
        if yLog:
            yvals = logZeroNaN(yvals)

        if cQuant is not None:
            cvals = sim.subhalos(cQuant)

            if cLog:
                cvals = logZeroNaN(cvals)

            # normalize to [0, 1] for colormap
            cvals_norm = (cvals - cMinMax[0]) / (cMinMax[1] - cMinMax[0])
            cvals_norm = np.clip(cvals_norm, 0, 1)

            # convert to colors using a colormap
            cmap = plt.get_cmap("turbo")
            colors_cmap = cmap(cvals_norm)

        # which subhalo(s) to include?
        if f_selection is not None:
            subhaloIDs = f_selection(sim)
        else:
            subhaloIDs = [sim.zoomSubhaloID]

        # loop over each subhalo
        for j, subhaloID in enumerate(subhaloIDs):
            xval = xvals[subhaloID]
            yval = yvals[subhaloID]

            x.append(xval)
            y.append(yval)

            if verbose:
                if np.isnan(xval) or np.isnan(yval):
                    print(f"NaN in {sim.simName} {xQuant}={xval} {yQuant}={yval}")
                if xval < xMinMax[0] or xval > xMinMax[1] or yval < yMinMax[0] or yval > yMinMax[1]:
                    print(f"Out of bounds in {sim.simName} {xQuant}={xval:.3f} {yQuant}={yval:.3f}")

            marker_lim = False  # None
            if np.isnan(yval) or yval < yMinMax[0] or yval > yMinMax[1]:
                if yval < yMinMax[0] or np.isnan(yval):
                    yval = yMinMax[0] + (yMinMax[1] - yMinMax[0]) / 25 * rng.uniform(0.2, 0.8)
                if yval > yMinMax[1]:
                    yval = yMinMax[1]
                if verbose:
                    print(f" set [y] {yQuant}={yval:.3f} for visibility.")
                marker_lim = True  # 11 #CARETDOWNBASE #r'$\downarrow$'

            if np.isnan(xval) or xval < xMinMax[0] or xval > xMinMax[1]:
                if xval < xMinMax[0] or np.isnan(xval):
                    xval = xMinMax[0] + (xMinMax[1] - xMinMax[0]) / 25 * rng.uniform(0.2, 0.8)
                if xval > xMinMax[1]:
                    xval = xMinMax[1]
                if verbose:
                    print(f" set [x] {xQuant}={xval:.3f} for visibility.")
                marker_lim = True  # 8 #CARETLEFTBASE #r'$\leftarrow$'

            # color
            if cQuant is None:
                # set by zoom hInd
                c = colors[hInds.index(sim.hInd)]
            else:
                # or set by some other subhalo quantity via colormap
                c = colors_cmap[subhaloID]
                # if marker_lim:
                #    c = "#555555"  # override with gray for out-of-bounds points

            # marker set by variant
            marker = markers[variants.index(sim.variant) % len(markers)]

            # automatic marker style: size set by resolution
            if markerstyle is None:
                ms_loc = 19  #
                if len(res) >= 3:
                    # resolution convergence study
                    ms_loc = (sim.res - 10) * 2.5 + 4
                if sizefac < 1:
                    ms_loc -= 6
                # lw_loc = sim.res - 10

                # filled for main target, open for additional halos
                marker_loc = {"ms": ms_loc, "fillstyle": "full"}
                if j > 0:
                    marker_loc["fillstyle"] = "none"
                    marker_loc["markeredgewidth"] = 2
                    marker_loc["ms"] = ms_loc - 4
            else:
                marker_loc = dict(markerstyle)

            if "zorder" in marker_loc and marker_loc["zorder"] == "rev":
                # rasterize, and reverse order (first sim i.e. most massive is on top)
                marker_loc["zorder"] = -10 - (_i + 1)
            if "zorder" in marker_loc and marker_loc["zorder"] == "random":
                # rasterize, and randomize (unbiased with respect to which sim they came from)
                marker_loc["zorder"] = -10 - rng.uniform(1, 2)
            #    # this doesn't work, only gives a single zorder to the whole pointset, would have to
            #      combine across the sims first, then randomly shuffle (or use individual plot calls)

            clip = False if marker_lim else True

            if yQuant == "mass_smbh" and sim.run == "structures":
                # bring any points below the seed mass up (unimportant noise in MASSIVE_SEEDS without further growth)
                if yval < 3.0:
                    yval = 3.0

            (l,) = ax.plot(xval, yval, marker=marker, clip_on=clip, label="", color=c, **marker_loc)

            if tracks and sim.hasMergerTree:
                # various criterion for how far back to go
                max_z = max(10.0, sim.redshift + 5.0)
                dz = 0.2
                min_mstar = 4.5

                if not isinstance(tracks, bool):
                    dz = tracks

                z_vals = None
                if str(tracks) != "all" and not (sim.simName == "h1958_L14_ST15" and subhaloID == 0 and sim.snap > 336):
                    z_vals = np.arange(sim.redshift + dz, max_z, dz)

                # load requested quantities along the merger tree (MPB) for this subhalo
                quants = [xQuant, yQuant] if cQuant is None else [xQuant, yQuant, cQuant]
                mpb = sim.quantMPB(sim.zoomSubhaloID, quants=quants, z_vals=z_vals)

                if sim.simName == "h1958_L14_ST15" and subhaloID == 0 and sim.snap > 336:
                    # MPB tracking of main target is broken at index 60, snap 337, where it decides on sub 150 (mstar=0)
                    # instead sub 0 has the correct mstar, but no MPB, on to snap 336 where sub 0 has a good MPB
                    sim_loc = sim.copy()
                    sim_loc.setSnap(336)
                    mpb_loc = sim_loc.quantMPB(subhaloID, quants=quants)
                    # assert np.count_nonzero(np.isfinite(mpb[xQuant][-mpb_loc[xQuant].size :])) == 0 # e.g. m200 ok
                    # assert np.count_nonzero(np.isfinite(mpb[yQuant][-mpb_loc[yQuant].size :])) == 0

                    mpb[xQuant][-mpb_loc[xQuant].size :] = mpb_loc[xQuant]  # patch
                    mpb[yQuant][-mpb_loc[yQuant].size :] = mpb_loc[yQuant]  # patch
                    if cQuant is not None:
                        # assert np.count_nonzero(np.isfinite(mpb[cQuant][-mpb_loc[cQuant].size :])) == 0
                        mpb[cQuant][-mpb_loc[cQuant].size :] = mpb_loc[cQuant]  # patch

                    # sample at a number of discrete redshifts (did not do it within quantMPB for this case)
                    if str(tracks) != "all":
                        z_vals = np.arange(sim.redshift + dz, max_z, dz)
                        z_inds = np.array([closest(mpb["z"], z_val)[1] for z_val in z_vals])
                        mpb[xQuant] = mpb[xQuant][z_inds]
                        mpb[yQuant] = mpb[yQuant][z_inds]
                        if cQuant is not None:
                            mpb[cQuant] = mpb[cQuant][z_inds]

                x_track = mpb[xQuant]
                y_track = mpb[yQuant]

                if xLog:
                    x_track = logZeroNaN(x_track)
                if yLog:
                    y_track = logZeroNaN(y_track)

                x.extend(x_track)
                y.extend(y_track)

                if cQuant is not None:
                    c_track = mpb[cQuant]

                    if cLog:
                        c_track = logZeroNaN(c_track)

                    # normalize to [0, 1] for colormap
                    c_track_norm = (c_track - cMinMax[0]) / (cMinMax[1] - cMinMax[0])
                    c_track_norm = np.clip(c_track_norm, 0, 1)

                    # convert to colors using a colormap
                    xy_c = cmap(c_track_norm)

                if "mstar" in yQuant:
                    # for high-res runs, show only points above 100 star particles
                    w = np.where(y_track >= min_mstar)[0]
                    x_track = x_track[w]
                    y_track = y_track[w]

                if x_track.size == 0:
                    continue

                # plot as series of markers, set color
                alpha = 1.0

                if cQuant is None:
                    # variable alpha, decaying towards high redshift
                    alpha = np.linspace(1.0, 0.6, x_track.size)

                    r, g, b = to_rgb(l.get_color())
                    xy_c = [[r, g, b, a] for a in alpha]

                ax.scatter(x_track, y_track, marker=marker, color=xy_c, alpha=alpha)

                # plot as line
                # points = np.vstack((x_track, y_track)).T.reshape(-1, 1, 2)
                # segments = np.hstack((points[:-1], points[1:]))
                # lc = LineCollection(segments, array=alpha, color=l.get_color(), lw=lw_loc)
                # line = ax.add_collection(lc)

    # color bar
    if cQuant is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=cMinMax[0], vmax=cMinMax[1]))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, pad=0.02)
        cb.set_label(clabel)  # cb.ax.set_ylabel(clabel)

    # running median of all zoom points?
    if median:
        binsize = 0.25
        if isinstance(median, float):
            binsize = median
        xm, ym, _, pm = running_median(np.array(x), np.array(y), binSize=binsize, percs=[16, 50, 84])

        ax.fill_between(xm, pm[0, :], pm[-1, :], color="#555", alpha=0.2)
        ax.plot(xm, ym, color="#555", lw=lw, alpha=0.8)

    # halos from parent box: at the same redshift as the zooms?
    if parents:
        sim_parent = sims[0].sP_parent.copy()

        parent_GroupFirstSub = sim_parent.halos("GroupFirstSub")
        subhaloInds = parent_GroupFirstSub[hInds]

        # load quantities at display redshift
        sim_parent_load = sim_parent.copy()
        sim_parent_load.setRedshift(sims[0].redshift)

        xvals = sim_parent_load.subhalos(xQuant)
        yvals = sim_parent_load.subhalos(yQuant)

        for i, subhaloInd in enumerate(subhaloInds):
            # zooms at a different redshift than the parent volume?
            if np.abs(sims[0].redshift - sim_parent.redshift) > 0.1:
                parent_mpb = sim_parent.loadMPB(subhaloInds[i])
                _, target_ind = closest(parent_mpb["Redshift"], sims[0].redshift)
                subhaloInd = parent_mpb["SubfindID"][target_ind]

            # final redshift point
            xval = xvals[subhaloInd]
            yval = yvals[subhaloInd]

            label = "hX in %s" % (sim_parent_load.simName) if i == 0 else ""
            (l,) = ax.plot(xval, yval, markers[len(variants) % len(markers)], color="#555", label=label)
            # print(f"parent {sim_parent_load.simName} h{hInd} {subhaloInd = } {xQuant}={xval:.3f} {yQuant}={yval:.3f}")

            # time evolution tracks
            if tracks and 0 and sim.hasMergerTree:
                mpb = sim_parent_load.quantMPB(subhaloInd, quants=[xQuant, yQuant])
                ax.plot(mpb[xQuant], mpb[yQuant], "-", color=l.get_color(), alpha=0.3)

    # finish and save plot
    if f_post is not None:
        f_post(ax, sims, x=np.array(x), y=np.array(y))

    if legend == "dev":
        _add_legends(ax, hInds, res, variants, colors)
    elif legend == "simple" and cQuant is None:
        _add_legends_simple(ax, hInds, res, variants, colors, locs=legend_locs, ncols=legend_ncols, fill=legend_fill)

    cStr = f"-c-{cQuant}" if cQuant is not None else ""
    saveNameDefault = f"scatter2d_evo_{xQuant}-vs-{yQuant}{cStr}.pdf"
    _finish_plot(fig, saveFilename, saveNameDefault)


# load helper (called both for individual zooms and parent box halos)
@cache
def _load_sfh(sim, quant, subhaloInd, maxpts=1000, dt_sfh=1.0):
    """Helper to load a SFH using stellar ages, for a single subhalo."""
    # load all (initial) stellar masses and formation times to create a high time resolution SFH
    # note: no aperture applied, so this does not equal Mstar or SFR in any aperture smaller than the whole subhalo
    star_zform = sim.snapshotSubset("stars_real", "z_form", subhaloID=subhaloInd)
    star_mass = sim.snapshotSubset("stars_real", "mass_ini", subhaloID=subhaloInd)

    if quant in ["mstar2", "mstar2_log", "sfr2"]:
        # restrict to stars within twice the stellar half mass radius for consistency
        star_rad = sim.snapshotSubset("stars_real", "rad", subhaloID=subhaloInd)
        star_rad /= sim.subhalo(subhaloInd)["SubhaloHalfmassRadType"][sim.ptNum("stars")]

        if star_rad.max() > sim.boxSize * 10:
            print(f"Warning: {sim.simName} sub {subhaloInd} has stars at large radii, skip aperture restriction.")
        else:
            w = np.where(star_rad <= 2.0)
            star_mass = star_mass[w]
            star_zform = star_zform[w]

    # sort by formation time
    sort_inds = np.argsort(star_zform)[::-1]
    star_zform = star_zform[sort_inds]
    star_mass = star_mass[sort_inds]

    if "sfr" in quant:
        # sfh (sfr vs redshift)
        star_mass = sim.units.codeMassToMsun(star_mass)
        star_tform = sim.units.redshiftToAgeFlat(star_zform)

        # bin and convert to rate
        # nbins_sfh = int(np.round(sim.units.redshiftToAgeFlat(sim.redshift) * 1e3 / 10))
        tbins = np.arange(0.0, sim.units.redshiftToAgeFlat(sim.redshift), dt_sfh / 1000)  # Gyr
        dt_Myr = (tbins[1] - tbins[0]) * 1e3  # Myr
        tbins_cen = 0.5 * (tbins[1:] + tbins[:-1])
        zbins_cen = sim.units.ageFlatToRedshift(tbins_cen)

        sfr_zbin = np.zeros_like(tbins)
        mstar_check = 0.0
        for i in range(1, tbins.size):
            w = np.where((star_tform >= tbins[i - 1]) & (star_tform < tbins[i]))
            dt = (tbins[i] - tbins[i - 1]) * 1e9  # yr
            sfr_zbin[i] = np.sum(star_mass[w]) / dt  # Msun/yr
            mstar_check += sfr_zbin[i] * dt  # Msun

        return {"z": zbins_cen, "dt_Myr": dt_Myr, "mass_or_sfr": logZeroNaN(sfr_zbin)}  # log Msun/yr
    else:
        # cumulative stellar mass at each formation time
        star_mass = sim.units.codeMassToLogMsun(np.cumsum(star_mass))

        # coarsen to e.g. ~1000 max points to reduce size
        stride = np.max([1, int(star_zform.size / maxpts)])
        star_zform = star_zform[::stride]
        star_mass = star_mass[::stride]

        return {"z": star_zform, "mass_or_sfr": star_mass}  # log Msun


def _filter_time_track(vals_track, monotonic=False, smooth_custom=False):
    if monotonic:
        # inforce montonically increasing with time
        cur_max = -np.inf
        for i in range(vals_track.size - 1, 0, -1):
            if np.isnan(vals_track[i]):
                continue
            if vals_track[i] > cur_max:
                cur_max = vals_track[i]
            else:
                vals_track[i] = cur_max

    if smooth_custom:
        # (iteratively) fill any single gaps
        for _niter in range(10):
            for i in range(vals_track.size - 2, 1, -1):
                if np.isnan(vals_track[i]) and (np.isfinite(vals_track[i - 1]) or np.isfinite(vals_track[i + 1])):
                    vals_track[i] = np.nanmean([vals_track[i - 1], vals_track[i + 1]])

        # smooth (possibly again) (different parameters, default sKn=5, sKo=3) (e.g. after log)
        if vals_track.size >= 10:
            vals_track = savgol_filter(vals_track, 10, 1)

    return vals_track


def tracks1d(
    sims: list[simParams],
    quant: str,
    xlim: list[float] = None,
    ylim: list[float] = None,
    sfh_lin: bool = False,
    sfh_treebased: bool = False,
    smooth: bool = False,
    monotonic: bool = False,
    smooth_custom: bool = False,
    treeName: str = None,
    parents: bool = True,
    color: str = None,
    sizefac: float = 1.0,
    legend: str = "dev",
    legend_locs: list[str] = None,
    legend_ncols: list[int] = None,
    legend_fill: bool = True,
    f_selection: Callable = None,
    f_pre: Callable = None,
    f_post: Callable = None,
    saveFilename: str = None,
) -> None:
    """Evolution of a quantity versus redshift.

    Designed for comparison between many zoom runs, including the target subhalo (or a few) from each.

    Args:
      sims: list of simulations to compare.
      quant: name of quantity to plot.
      xlim: if not None, 2-tuple that overrides default x-axis (redshift) limits.
      ylim: if not None, 2-tuple that overrides default y-axis limits.
      sfh_lin: show SFH with linear y-axis.
      sfh_treebased: if True, use merger tree-based tracks even for SFH-related quantities.
      smooth: if True, smooth the tracks in time (only for tree/quantMPB-based fields).
      monotonic: if True, enforce that tracks are monotonically increasing (e.g. avoid spurious dips).
      smooth_custom: if True, apply custom smoothing to the tracks.
      treeName: if not None, the name of the merger tree to use for the tracks (otherwise, use SubLink as default).
      parents: if True, plot the original halos from the parent box for comparison.
      color: if not None, override default color scheme and use this color for all lines.
      sizefac: multiplier on figure size, can be scalar or 2-tuple.
      legend : either 'dev' (default),  'simple', or 'none', to determine how legend(s) are shown.
      legend_locs: if not None, a list of two strings indicating the locations of the two legends.
      legend_ncols: if not None, a list of two integers indicating the number of columns for the two legends.
      legend_fill: if True, fill the legend background with a white box (default). If False, no background.
      f_selection: if not None, this 'custom' function hook is called to determine which
        subhalo IDs to plot for each sim. It must accept a single argument: the simulation object,
        and return a list of subhalo IDs to plot. If None, defaults to sim.zoomSubhaloID only.
      f_pre (function): if not None, this 'custom' function hook is called just before plotting.
        It must accept two arguments: the figure axis, and a list of simulation objects)
      f_post (function): if not None, this 'custom' function hook is called just after plotting.
        It must accept two arguments (the figure axis, and a list of simulation objects), and **kwargs (x and y tracks).
      saveFilename: name (and extension, setting format) of output plot. Automatic if None.
    """
    # quantities based on stellar formation times of stars in the final snapshot, as opposed to tree MPBs
    star_zform_quants = ["mstar2_log", "mstar_log", "mstar_tot_log", "sfr", "sfr2"]
    if sfh_treebased:
        star_zform_quants = []  # use merger tree-based tracks for all quantities

    # currently assume all sims have the same parent
    sim_parent = sims[0].sP_parent

    for sim in sims:
        assert sim.sP_parent.simName == sim_parent.simName, "All sims must have the same parent box."

    # unique list of included halo IDs, resolutions, and variants
    hInds = sorted({sim.hInd for sim in sims})
    res = sorted({sim.res for sim in sims})
    variants = sorted({sim.variant for sim in sims})

    # field metadata
    _, ylabel, yMinMax, _ = sims[0].simSubhaloQuantity(quant)
    if ylim is not None:
        yMinMax = ylim
    if sfh_lin:
        yMinMax[0] = 0.0
        yMinMax[1] = 1.0
        ylabel = ylabel.replace("log ", "")

    xMinMax = [10.0, 2.9] if xlim is None else xlim

    # start plot
    fig, ax = plt.subplots(figsize=figsize * np.array(sizefac))

    ax.set_xlabel("Redshift")
    ax.set_ylabel(ylabel)

    ax.set_xlim(xMinMax)
    ax.set_ylim(yMinMax)

    if f_pre is not None:
        f_pre(ax, sims)

    x = []
    y = []

    if quant in star_zform_quants:
        assert not monotonic, "Not a good idea for SFR, check."

        ylabel = ylabel.replace(r"<2r_{\star},", "")  # aperture restriction on SFH not yet implemented

        if np.min(xMinMax) > 9.0:
            xx = np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 19.99])
            xlabels = np.array(["10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20"])
        elif np.min(xMinMax) > 5.0:
            xx = np.array([5.5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
            xlabels = np.array(["5.5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15"])
        else:
            xx = np.array([3, 4, 5, 6, 8, 10, 12])
            xlabels = np.array(["3", "4", "5", "6", "8", "10", "12"])

        w = np.where((xx < xMinMax[0]) & (xx >= xMinMax[1]))[0]

        ax.set_xscale("log")
        ax.set_xticks(xx[w])
        ax.set_xticklabels(xlabels[w])
        ax.xaxis.minorticks_off()

    # individual zoom runs
    for _i, sim in enumerate(sims):
        # which subhalo(s) to include?
        if f_selection is not None:
            subhaloIDs = f_selection(sim)
        else:
            if sim.haloInd is None:
                subhaloIDs = [sim.zoomSubhaloID]
            else:
                subhaloIDs = [sim.halo(sim.haloInd)["GroupFirstSub"]]

        # load
        vals, _, _, valLog = sim.simSubhaloQuantity(quant)

        # loop over each subhalo
        for j, subhaloID in enumerate(subhaloIDs):
            val = vals[subhaloID]
            if valLog and not sfh_lin:
                val = logZeroNaN(val)

            # if only one hInd, then use color for different subhalos
            if len(hInds) == 1:
                c = colors[j]
            else:
                # more than one hInd, use for color
                c = colors[hInds.index(sim.hInd)]

            # marker and ls set by variant
            marker = markers[variants.index(sim.variant) % len(markers)]
            linestyle = linestyles[variants.index(sim.variant) % len(linestyles)]

            # marker size set by resolution
            ms_loc = (sim.res - 10) * 2.5 + 3
            lw_loc = lw  # (sim.res - 10) if len(res) > 1 else lw
            alpha = 1.0

            # if only one hInd, then use color for either variant or res
            if len(hInds) == 1:
                marker = markers[0]
                linestyle = linestyles[0]

                if len(variants) > 1 and len(res) == 1:
                    c = colors[variants.index(sim.variant) % len(colors)]
                if len(res) > 1 and len(variants) == 1:
                    c = colors[res.index(sim.res) % len(colors)]
                if len(res) > 1 and len(variants) > 1:
                    c = colors[res.index(sim.res)]
                    linestyle = linestyles[variants.index(sim.variant) % len(linestyles)]

                # if len(subhaloIDs) > 1 and len(variants) <= 2:
                #    linestyle = linestyles[np.min([j, 1])]
            else:
                # more than one hInd, additional subhalos are faint
                if j > 0:
                    alpha = 0.3
                    lw_loc = lw - 1

            # color override
            if color is not None:
                c = color

            # final redshift marker
            if len(hInds) == 1 or j == 0:
                (l,) = ax.plot(sim.redshift, val, marker, color=c, markersize=ms_loc, alpha=alpha, label="")

            # time track
            if quant in star_zform_quants:
                # special case: stellar mass growth or SFH
                if sim.subhalo(subhaloID)["SubhaloLenType"][sim.ptNum("stars")] == 0:
                    print(f"[{sim}] no stars in {subhaloID = }, skipping [{quant}].")
                    continue

                sfh = _load_sfh(sim, quant, subhaloID)  # 1 Myr by default
                sfh_10 = _load_sfh(sim, quant, subhaloID, dt_sfh=10.0)  # 10 Myr bins
                sfh_10["z"] += 0.05  # correct bin offset

                if "instant" in ylabel:
                    ax.set_ylabel(ylabel.replace("instant", r"\Delta t = %d Myr" % sfh["dt_Myr"]))

                    if len(hInds) == 1:
                        ax.set_ylabel(ylabel.replace("instant", ""))

                if sfh_lin:
                    sfh["mass_or_sfr"] = 10.0 ** sfh["mass_or_sfr"]
                    sfh_10["mass_or_sfr"] = 10.0 ** sfh_10["mass_or_sfr"]

                w = np.where(sfh["z"] < xMinMax[0])
                w_10 = np.where(sfh_10["z"] < xMinMax[0])
                c = l.get_color()

                if len(hInds) == 1 and hInds[0] < 800000:
                    # overplot 1 Myr and 10 Myr
                    ax.plot(sfh["z"][w], sfh["mass_or_sfr"][w], ls=linestyle, lw=lw_loc, color=c, alpha=0.7)
                    ax.plot(sfh_10["z"][w_10], sfh_10["mass_or_sfr"][w_10], ls=linestyle, lw=lw_loc, color=c, alpha=1.0)
                else:
                    ax.plot(sfh["z"][w], sfh["mass_or_sfr"][w], ls=linestyle, lw=lw_loc, color=c, alpha=alpha)

                # extend to symbol
                if len(w[0]) > 0:
                    x = sfh["z"][w][-1]
                    y = sfh["mass_or_sfr"][w][-1]
                    ax.plot([x, sim.redshift], [y, y], ls=linestyle, lw=lw_loc, color=c, alpha=alpha)
            else:
                # general case
                mpb = sim.quantMPB(subhaloID, quants=[quant], smooth=smooth, treeName=treeName)

                if mpb is None:
                    print(" SKIP!")
                    continue

                vals_track = mpb[quant]
                if valLog and not sfh_lin:
                    vals_track = logZeroNaN(vals_track)

                if sim.simName == "h1958_L14_ST15" and subhaloID == 0:
                    # MPB tracking of main target is broken at index 60, snap 337, where it decides on sub 150 (mstar=0)
                    # instead sub 0 has the correct mstar, but no MPB, on to snap 336 where sub 0 has a good MPB
                    sim_loc = sim.copy()
                    sim_loc.setSnap(336)
                    mpb_loc = sim_loc.quantMPB(subhaloID, quants=[quant], smooth=smooth, treeName=treeName)
                    assert np.count_nonzero(np.isfinite(vals_track[-mpb_loc[quant].size :])) == 0

                    if valLog and not sfh_lin:
                        mpb_loc[quant] = logZeroNaN(mpb_loc[quant])

                    vals_track[-mpb_loc[quant].size :] = mpb_loc[quant]  # patch

                vals_track = _filter_time_track(vals_track, monotonic=monotonic, smooth_custom=smooth_custom)

                ax.plot(mpb["z"], vals_track, ls=linestyle, lw=lw_loc, color=l.get_color(), alpha=alpha)

                x.append(mpb["z"])
                y.append(vals_track)

    # galaxies from parent box
    if parents:
        vals = sim_parent.subhalos(quant)
        parent_GroupFirstSub = sim_parent.halos("GroupFirstSub")

        for i, hInd in enumerate(hInds):
            # load
            subhaloInd = parent_GroupFirstSub[hInd]
            val = vals[subhaloInd]

            label = "hX in %s" % (sim_parent.simName) if i == 0 else ""
            if len(hInds) == 1:
                label = "h%d in %s" % (hInds[0], sim_parent.simName)

            # final redshift marker
            if sim_parent.redshift >= xMinMax[1]:
                (l,) = ax.plot(sim_parent.redshift, val, markers[3], color="#555", label=label)

            # time track
            if quant in star_zform_quants:
                # special case: stellar mass growth or SFH
                if sim_parent.subhalo(subhaloInd)["SubhaloLenType"][sim.ptNum("stars")] == 0:
                    print(f"[{sim}] no stars in {subhaloInd = }, skipping [{quant}].")
                    continue

                sfh = _load_sfh(sim_parent, quant, subhaloInd)

                w = np.where((sfh["z"] >= 0.0) & (sfh["z"] < xMinMax[0]))
                ax.plot(sfh["z"][w], sfh["mass_or_sfr"][w], "-", color="#555", alpha=1.0, label=label)
            else:
                # general case
                pass
                # mpb = sim_parent.quantMPB(subhaloInd, quants=[quant])
                # ax.plot(mpb['z'], mpb[quant], ls=linestyle, color='#555', alpha=1.0, label=label)

    # finish and save plot
    if f_post is not None:
        f_post(ax, sims, x=x, y=y)

    if legend == "dev":
        _add_legends(ax, hInds, res, variants, colors, lineplot=True)
    elif legend == "simple":
        leg_colors = colors if not color else [color]
        haloInd = sims[0].haloInd if len(sims) == 1 else None
        _add_legends_simple(
            ax,
            hInds,
            res,
            variants,
            leg_colors,
            lineplot=True,
            locs=legend_locs,
            ncols=legend_ncols,
            fill=legend_fill,
            haloInd=haloInd,
        )

    hStr = "" if len(set(hInds)) > 1 else "_h%d" % hInds[0]
    if sim.haloInd is not None:
        hStr += chr(ord("a") + sim.haloInd)  # 0->a, 1->b, and so on
    tStr = "_tree" if sfh_treebased else ""
    saveNameDefault = f"tracks1d_evo_{quant}-vs-redshift{hStr}{tStr}.pdf"

    _finish_plot(fig, saveFilename, saveNameDefault)


def tracks2d(
    sims: list[simParams],
    xquant: str,
    yquant: str,
    xlim: list[float] = None,
    ylim: list[float] = None,
    smooth: bool = False,
    monotonic: bool = False,
    smooth_custom: bool = False,
    treeName: str = None,
    parents: bool = True,
    color: str = None,
    clim: list[float] = None,
    sizefac: float = 1.0,
    legend: str = "dev",
    legend_locs: list[str] = None,
    legend_ncols: list[int] = None,
    legend_fill: bool = True,
    f_selection: Callable = None,
    f_pre: Callable = None,
    f_post: Callable = None,
    saveFilename: str = None,
) -> None:
    """Evolution of two quantities (x and y-axes) versus time.

    Args:
      sims: list of simulations to compare.
      xquant: name of quantity to plot on x-axis.
      yquant: name of quantity to plot on y-axis.
      xlim: if not None, 2-tuple that overrides default x-axis (redshift) limits.
      ylim: if not None, 2-tuple that overrides default y-axis limits.
      smooth: if True, smooth the tracks in time (only for tree/quantMPB-based fields).
      monotonic: if True, enforce that tracks are monotonically increasing (e.g. avoid spurious dips).
      smooth_custom: if True, apply custom smoothing to the tracks.
      treeName: if not None, the name of the merger tree to use for the tracks (otherwise, use SubLink as default).
      parents: if True, plot the original halos from the parent box for comparison.
      color: constant color for all lines, or name of quantity to color by (e.g. 'redshift').
      clim: if color is a quantity, this 2-tuple sets the limits for the colormap.
      sizefac: multiplier on figure size, can be scalar or 2-tuple.
      legend : either 'dev' (default),  'simple', or 'none', to determine how legend(s) are shown.
      legend_locs: if not None, a list of two strings indicating the locations of the two legends.
      legend_ncols: if not None, a list of two integers indicating the number of columns for the two legends.
      legend_fill: if True, fill the legend background with a white box (default). If False, no background.
      f_selection: if not None, this 'custom' function hook is called to determine which
        subhalo IDs to plot for each sim. It must accept a single argument: the simulation object,
        and return a list of subhalo IDs to plot. If None, defaults to sim.zoomSubhaloID only.
      f_pre (function): if not None, this 'custom' function hook is called just before plotting.
        It must accept two arguments: the figure axis, and a list of simulation objects)
      f_post (function): if not None, this 'custom' function hook is called just after plotting.
        It must accept two arguments (the figure axis, and a list of simulation objects), and **kwargs (x and y tracks).
      saveFilename: name (and extension, setting format) of output plot. Automatic if None.
    """
    # currently assume all sims have the same parent
    sim_parent = sims[0].sP_parent

    for sim in sims:
        assert sim.sP_parent.simName == sim_parent.simName, "All sims must have the same parent box."

    # unique list of included halo IDs, resolutions, and variants
    hInds = sorted({sim.hInd for sim in sims})
    res = sorted({sim.res for sim in sims})
    variants = sorted({sim.variant for sim in sims})

    # field metadata
    _, xlabel, xMinMax, _ = sims[0].simSubhaloQuantity(xquant)
    _, ylabel, yMinMax, _ = sims[0].simSubhaloQuantity(yquant)
    if xlim is not None:
        xMinMax = xlim
    if ylim is not None:
        yMinMax = ylim

    if color is not None and not is_color_like(color):
        _, clabel, cMinMax, cLog = sims[0].simSubhaloQuantity(color)
        if clim is not None:
            assert clim[0] < clim[1], "Otherwise colorbar is flipped."
            cMinMax = clim

    # start plot
    fig, ax = plt.subplots(figsize=figsize * np.array(sizefac))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xlim(xMinMax)
    ax.set_ylim(yMinMax)

    if f_pre is not None:
        f_pre(ax, sims)

    x = []
    y = []

    # individual zoom runs
    for _i, sim in enumerate(sims):
        # which subhalo(s) to include?
        if f_selection is not None:
            subhaloIDs = f_selection(sim)
        else:
            subhaloIDs = [sim.zoomSubhaloID]

        # load
        xvals, _, _, xlog = sim.simSubhaloQuantity(xquant)
        yvals, _, _, ylog = sim.simSubhaloQuantity(yquant)

        if color is not None and not is_color_like(color):
            cvals, _, _, clog = sim.simSubhaloQuantity(color)
            if clog:
                cvals = logZeroNaN(cvals)

            # normalize to [0, 1] for colormap
            cvals_norm = (cvals - cMinMax[0]) / (cMinMax[1] - cMinMax[0])
            cvals_norm = np.clip(cvals_norm, 0, 1)

            # convert to colors using a colormap
            cmap = plt.get_cmap("turbo")
            colors_cmap = cmap(cvals_norm)

        # loop over each subhalo
        for j, subhaloID in enumerate(subhaloIDs):
            xval = xvals[subhaloID]
            yval = yvals[subhaloID]
            if xlog:
                xval = logZeroNaN(xval)
            if ylog:
                yval = logZeroNaN(yval)

            # marker and ls set by variant
            marker = markers[variants.index(sim.variant) % len(markers)]
            linestyle = linestyles[variants.index(sim.variant) % len(linestyles)]

            # marker size set by resolution
            ms_loc = (sim.res - 10) * 2.0 + 3
            lw_loc = lw  # (sim.res - 10) if len(res) > 1 else lw
            alpha = 1.0

            # if only one hInd, then use color for either variant or res
            if len(hInds) == 1:
                c = colors[j]
            else:
                # more than one hInd, additional subhalos are faint
                c = colors[hInds.index(sim.hInd)]

                if j > 0:
                    alpha = 0.3
                    lw_loc = lw - 1

            # color override
            if color is not None:
                if is_color_like(color):
                    # constant color
                    c = color
                else:
                    # custom quantity mapping
                    c = colors_cmap[subhaloID]

            # final redshift marker
            ax.plot(xval, yval, marker, color=c, markersize=ms_loc, alpha=alpha, label="")

            # time track
            quants = [xquant, yquant] if color is None else [xquant, yquant, color]
            mpb = sim.quantMPB(subhaloID, quants=quants, smooth=smooth, treeName=treeName)

            if mpb is None:
                print(" SKIP!")
                continue

            xvals_track = mpb[xquant]
            yvals_track = mpb[yquant]
            if xlog:
                xvals_track = logZeroNaN(xvals_track)
            if ylog:
                yvals_track = logZeroNaN(yvals_track)
            if color is not None and not is_color_like(color):
                c_track = mpb[color]
                if clog:
                    c_track = logZeroNaN(c_track)

                # normalize to [0, 1] for colormap
                c_track_norm = (c_track - cMinMax[0]) / (cMinMax[1] - cMinMax[0])
                c_track_norm = np.clip(c_track_norm, 0, 1)

                # convert to colors using a colormap
                c = cmap(c_track_norm)

            xvals_track = _filter_time_track(xvals_track, monotonic=monotonic, smooth_custom=smooth_custom)
            yvals_track = _filter_time_track(yvals_track, monotonic=monotonic, smooth_custom=smooth_custom)

            if isinstance(c, (list, np.ndarray)):
                colored_line(xvals_track, yvals_track, c, ax=ax, ls=linestyle, lw=lw_loc, alpha=alpha)
            else:
                ax.plot(xvals_track, yvals_track, ls=linestyle, lw=lw_loc, color=c, alpha=alpha)

            x.append(xvals_track)
            y.append(yvals_track)

    # galaxies from parent box
    assert not parents, "Need to implement."

    # finish and save plot
    if f_post is not None:
        f_post(ax, sims, x=x, y=y)

    # color bar
    if color is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=cMinMax[0], vmax=cMinMax[1]))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, pad=0.02)
        cb.set_label(clabel)

    if legend == "dev":
        _add_legends(ax, hInds, res, variants, colors, lineplot=True)
    elif legend == "simple":
        leg_colors = colors if not color else [color]
        _add_legends_simple(
            ax, hInds, res, variants, leg_colors, lineplot=True, locs=legend_locs, ncols=legend_ncols, fill=legend_fill
        )

    hStr = "" if len(set(hInds)) > 1 else "_h%d" % hInds[0]
    saveNameDefault = f"tracks2d_evo_{xquant}-vs-{yquant}-{color}{hStr}.pdf"

    _finish_plot(fig, saveFilename, saveNameDefault)

# Figs 3-4 and the mean spectra (make_paper_plots.py). For the zaug models, H I and Ca II, cbh24 is in-family (s0910 in
# training), which make_paper_plots.py labels out-of-family.
import matplotlib.axes
import make_paper_plots

_set_title = matplotlib.axes.Axes.set_title


def set_title(self, label, *args, **kwargs):
    if isinstance(label, str) and label.startswith("cbh24"):
        label = label.replace("(Out-of-family)", "(In-family)")
    return _set_title(self, label, *args, **kwargs)


matplotlib.axes.Axes.set_title = set_title
make_paper_plots.make_line_profile_statistical_comparison_plots()

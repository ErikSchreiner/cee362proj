import matplotlib.pyplot as plt


def plotParams():
    font=17
    line=2
    plt.rcParams['xtick.bottom'] = True
    plt.rcParams['ytick.left'] = True
    plt.rcParams['xtick.direction'] = 'in'
    plt.rcParams['ytick.direction'] = 'in'
    plt.rcParams['mathtext.default'] = 'regular'
    # Change font size: http://www.futurile.net/2016/02/27/matplotlib-beautiful-plots-with-style/
    plt.rcParams['font.size'] = font
    plt.rcParams['axes.labelsize'] = font
    plt.rcParams['axes.labelweight'] = 'regular'
    plt.rcParams['axes.titleweight'] = 'regular'
    plt.rcParams['figure.labelweight'] = 'regular'
    plt.rcParams['xtick.labelsize'] = font
    plt.rcParams['ytick.labelsize'] = font
    plt.rcParams['legend.fontsize'] = font
    plt.rcParams['figure.titlesize'] = font
    plt.rcParams['lines.linewidth'] = line
    plt.rcParams['axes.linewidth'] = line
    plt.rcParams['lines.markersize'] = 9

    # plt.rcParams["font.size"]=17

    # plt.rcParams['xtick.top'] = True
    plt.rcParams['xtick.direction'] = 'out'
    plt.rcParams['xtick.minor.visible'] = True
    # plt.rcParams['ytick.right'] = True
    plt.rcParams['ytick.direction'] = 'out'
    plt.rcParams['ytick.minor.visible'] = True
    plt.rcParams["xtick.major.width"] = line
    plt.rcParams["xtick.minor.width"]= line
    plt.rcParams["xtick.major.size"] = 6.5
    plt.rcParams["xtick.minor.size"] = 3.4
    plt.rcParams["ytick.major.width"] = line
    plt.rcParams["ytick.minor.width"]= line
    plt.rcParams["ytick.major.size"] = 6.5
    plt.rcParams["ytick.minor.size"] = 3.4
    
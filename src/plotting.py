import matplotlib.pyplot as plt ## for basic plotting
import seaborn as sns

def plot_accuracy(
    stcs_times,
    scores_list
):
    plt.figure()
    plt.plot(stcs_times, scores_list)
    plt.title('Classification of Response 0 to 3')
    plt.xlabel('Time (s)')
    plt.ylabel('Proportion correctly classif')
    plt.show()

    return plt


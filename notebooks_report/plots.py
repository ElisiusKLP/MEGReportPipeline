       
d
       ## PLOTTING THE CLASSIFICATION ACCURACY
        if plot_classifcation:
            fig, ax = plt.subplots()  # returns both fig and axes objects

            ax.plot(epochs.times, scores_list_samples)
            ax.set_title(f'{sub_id} Classification of Response {classes[0]} to {classes[n_classes-1]}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Proportion correctly classified')
            if show_plots:
                plt.show()
            if save_plots:
                fig.savefig(output_dir / f"{sub_id}_08_logr_accuracy.png", dpi=150)
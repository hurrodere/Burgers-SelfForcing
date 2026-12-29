import numpy as np
import matplotlib.pyplot as plt


tfRuns = [np.load(f"results/tf_seed{seed}.npy") for seed in range(8)]
tf = np.stack(tfRuns)
sfRuns = [np.load(f"results/sf_seed{seed}.npy") for seed in range(8)]
sf = np.stack(sfRuns)

sf_mean = sf.mean(axis = 1)
sf_sd = sf_mean.std(ddof= 1)
tf_mean = tf.mean(axis = 1)
tf_sd = tf_mean.std(ddof=1)

mean_sf = sf.mean(axis=0)
min_sf =  sf.min(axis=0)
max_sf = sf.max(axis=0)

mean_tf = tf.mean(axis=0)
min_tf = tf.min(axis=0)
max_tf = tf.max(axis=0)


print(sf_mean.mean(), sf_sd, tf_mean.mean(), tf_sd)

steps = np.arange(1, 100)
#tf graph
plt.plot(steps, mean_tf, label = "TF")
plt.fill_between(steps, min_tf, max_tf, alpha=0.2)

#sf graph
plt.plot(steps, mean_sf, label = "SF")
plt.fill_between(steps, min_sf, max_sf, alpha=0.2)


plt.yscale("log")
plt.xlabel("rollout step")
plt.ylabel("relative L2 error")
plt.legend()
plt.savefig("results/error_vs_step.png", dpi=200)
plt.show()
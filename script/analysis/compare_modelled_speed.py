from script.database.dtumobilitysurvey.load import load_dtumobilitysurvey
from script.filter.smooth2D import smooth_trip
from matplotlib import pyplot as plt

# Load database
load_dtumobilitysurvey()

example_6 = 'd2a5138b-a1e8-42d9-9624-598ee722afa2'

test_trip_id = example_6
trajectory=smooth_trip(test_trip_id, fixed_dt=False)

plt.figure(figsize=(10, 6))
plt.scatter(trajectory['v'], trajectory['dpos_dt'], alpha=0.5, edgecolors='w')
#
# plt.xlim(0,100)
# plt.ylim(0,100)

plt.title('Modelled speed vs. Position differential / time')
plt.xlabel('Modelled speed (m/s)')
plt.ylabel('Position differential / time (m/s)')
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()
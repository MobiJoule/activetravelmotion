from script.database import database
from script.database.dtumobilitysurvey.load import load_dtumobilitysurvey
import numpy as np
import pandas as pd
from plotnine import *
from plotnine import ggplot
from tqdm import tqdm

# Load database
load_dtumobilitysurvey()
storyline = database.get_storylines()
users = database.get_users()

#### Useful plots  ####
active_trips = storyline[storyline['mode'].isin(['Mode::Bicycle','Mode::Walk'])]

def get_trip_waypoints(trip_id):
    waypoints = database.get_waypoints(storyline_id=trip_id).copy()
    if len(waypoints) > 0:
        waypoints['n'] = len(waypoints)
        waypoints['mode'] = active_trips.loc[trip_id,'mode']
        waypoints.loc[waypoints.index[0],'delta'] = np.nan
    return waypoints

plot_data_list = [get_trip_waypoints(trip_id) for trip_id in tqdm(active_trips.index)]
plot_data = pd.concat(plot_data_list).join(users[['email','handset']])
plot_data.sort_values(['user_id','tracked_at'],inplace = True)
plot_data['delta10'] = plot_data['delta'].clip(upper = 10)
plot_data['accuracy25'] = plot_data['accuracy'].clip(upper = 25)
plot_data['wt'] = 1 / plot_data['n']
plot_data = plot_data[plot_data['delta'].notna() & ((plot_data['mode'] == "Mode::Bicycle") | (plot_data['mode'] == "Mode::Walk"))]

# Histogram of time differences, differentiated by device type
p = (ggplot(data = plot_data, mapping = aes(x = 'delta10',fill = 'mode',weight = 'wt')) +
     geom_histogram(binwidth = 1) +
     scale_x_continuous(breaks=list(range(0,11))) +
     facet_wrap('~handset', scales='free_y') +
     labs(x = 'Time difference (seconds)', y = 'Waypoint count (trip-weighted)'))
p.save("result/plot/frequency.png", width = 25, height = 20, dpi = 300)

# Accuracy differentiated by device type
p2 = (ggplot(data = plot_data, mapping = aes(x = 'accuracy25')) +
     geom_density() +
     scale_x_continuous(breaks=[0,5,10,15,20,25]) +
     facet_wrap('~handset', scales='free_y') +
     labs(x = 'accuracy (m)', y = 'density'))
p2.save("result/plot/accuracy.png", width = 25, height = 20, dpi = 300)
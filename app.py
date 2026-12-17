import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd 
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from itertools import combinations

#loading and cleaning data
data = pd.read_csv("nba_players.csv")
rosters = data[~data["team"].str.contains("TM")]

#Checks necessary
print("Rows:", len(data), "Rosters rows:", len(rosters))
print("Missing values:", data.isna().sum().sum())
print("Duplicate rows:", data.duplicated().sum())
print("Teams per season:", rosters.groupby("season")["team"].nunique())

season_teams = rosters.groupby(["player", "season"])["team"].nunique()
trade = season_teams[season_teams > 1].reset_index()
tm_rows = data[data["team"].str.contains("TM")][["player", "season"]]
non_tm_rows = trade.merge(tm_rows, on=["player", "season"], how="left", indicator=True)
print("Possible players with similar names", (non_tm_rows["_merge"] == "left_only").sum())

journeymen = 5

network = nx.Graph()
network.add_nodes_from(rosters["player"].unique())
for (season, team), roster in rosters.groupby(["season", "team"]):
    for player_a, player_b in combinations(roster["player"], 2):
        if network.has_edge(player_a, player_b):
            network[player_a][player_b]["weight"] += 1
        else: 
            network.add_edge(player_a, player_b, weight=1)
            
print("\nPlayers :", network.number_of_nodes())
print("Teammate pairs :", network.number_of_edges())
print("Connected :", nx.is_connected(network))

betweenness = nx.betweenness_centrality(network)

network_players = pd.DataFrame(index=list(network.nodes()))
network_players["teammates"] = pd.Series(dict(network.degree()))
network_players["teammate_seasons"] = pd.Series(dict(network.degree(weight="weight")))
network_players["betweenness"] = pd.Series(betweenness)
network_players["num_teams"] = rosters.groupby("player")["team"].nunique()
network_players["seasons"] = rosters.groupby("player")["season"].nunique()
network_players["teammates_per_season"] = network_players["teammates"] / network_players["seasons"]
network_players["repeat_factors"] = network_players["teammate_seasons"] / network_players["teammates"]
network_players["journeymen"] = network_players["num_teams"] >= journeymen

print("Average teammates per player:", round(network_players["teammates"].mean(), 1))
print("Average teammates for journeymen:", round(network_players[network_players["journeymen"]]["teammates"].mean(), 1))
print("Average teammates for non-journeymen:", round(network_players[~network_players["journeymen"]]["teammates"].mean(), 1))
print("Journeymen players:", network_players["journeymen"].sum())

features = ["points_per_game", "assists_per_game", "rebounds_per_game", 
            "threes_attempted_per_game", "steals_per_game", "blocks_per_game", 
            "minutes_per_game"]

averages = rosters[features].multiply(rosters["games_played"], axis=0)
averages["player"] = rosters["player"]
averages["games_played"] = rosters["games_played"]
totals = averages.groupby("player").sum()

players = totals[features].divide(totals["games_played"], axis=0)
players["games_played"] = totals["games_played"]

players = players[players["games_played"] >= 50]
print("Players with at least 50 games played:", len(players))

scaler = StandardScaler()
scaled_players = scaler.fit_transform(players[features])

k_values = range(2, 11)
inertia = []
silhouette = []

for k in k_values:
    model = KMeans(n_clusters=k, n_init=10, random_state=414)
    labels = model.fit_predict(scaled_players)
    score = silhouette_score(scaled_players, labels)
    inertia.append(model.inertia_)
    silhouette.append(score)
    print("k =", k, "Inertia:", round(model.inertia_), "Silhouette:", round(score, 4))
    
model = KMeans(n_clusters=5, n_init=10, random_state=414)
players["cluster"] = model.fit_predict(scaled_players)
    
centers = players.groupby("cluster")[features].mean()
cluster_names = {}
    
starting_bigs = centers["rebounds_per_game"].idxmax()
cluster_names[starting_bigs] = "Starting Big Men"
centers = centers.drop(starting_bigs)
    
scorers=centers["points_per_game"].idxmax()
cluster_names[scorers] = "Primary Scorers"
centers = centers.drop(scorers)
    
bench = centers["minutes_per_game"].idxmin()
cluster_names[bench] = "Deep Bench"
centers = centers.drop(bench)
    
backups = centers["blocks_per_game"].idxmax()
cluster_names[backups] = "Backup Big Men"
centers = centers.drop(backups)
    
shooters = centers.index[0]
cluster_names[shooters] = "Rotation Shooters"
    
players["cluster_name"] = players["cluster"].map(cluster_names)
    
seed_scores = []
for seed in range(10):
    labels = KMeans(n_clusters=5, n_init=10, random_state=seed).fit_predict(scaled_players)
    seed_scores.append(adjusted_rand_score(players["cluster"], labels))
print("Seed :lowest", round(min(seed_scores), 4), "highest", round(max(seed_scores), 4), "average", round(sum(seed_scores)/len(seed_scores), 4))
    
network_players["clusters_name"] = players["cluster_name"]
network_players["clusters_name"] = network_players["clusters_name"].fillna("No Cluster")
network_players.to_csv("nba_network_players.csv")

order = ["Starting Big Men", "Primary Scorers", "Rotation Shooters", "Backup Big Men", "Deep Bench", "No Cluster"]

cluster_order = order[:5]
clustered = network_players[network_players["clusters_name"].isin(cluster_order)]
top50 = network_players.nlargest(50, "betweenness")

groups = network_players.groupby("clusters_name")
summary = pd.DataFrame()
summary["players"] = groups.size()
summary["avg_teammates"] = groups["teammates"].mean()
summary["journeymen_pct"] = (groups["journeymen"].mean() * 100).round(1)
summary["teammates_per_season"] = groups["teammates_per_season"].mean().round(1)
summary["repeat_factors"] = groups["repeat_factors"].mean().round(2)
summary["avg_betweenness"] = (groups["betweenness"].mean() * 1000).round(2)
summary["top50"] = top50["clusters_name"].value_counts()
summary = summary.fillna(0)
summary["players_share"] = (summary["players"] / len(players) * 100).round(1)
summary["top50_share"] = (summary["top50"] / len(top50) * 100).round(1)
summary.to_csv("nba_clusters_summary.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)
print("Cluster connections:")
print(summary.loc[cluster_order])

long_careers = clustered[clustered["seasons"] >= 6]
long_groups = long_careers.groupby("clusters_name")
long_summary = pd.DataFrame()
long_summary["players"] = long_groups.size()
long_summary["avg_teammates"] = long_groups["teammates"].mean().round(0)
long_summary["avg_betweenness"] = (long_groups["betweenness"].mean() *1000).round(2)    
print("\nLong careers (6+ seasons):")
print(long_summary)

inside = clustered.groupby(["clusters_name", "journeymen"])[["teammates", "betweenness"]].mean().unstack()
inside["betweenness"] = (inside["betweenness"] * 1000).round(2)
inside["teammates"] = inside["teammates"].round(1)
print("\nJourneymen vs non-journeymen:")
print(inside)

print("Journey top 50 players:", top50["journeymen"].sum())
print("Average betweenness for journeymen:", round(clustered[clustered["journeymen"]]["betweenness"].mean()*1000, 2))
print("Average betweenness for non-journeymen:", round(clustered[~clustered["journeymen"]]["betweenness"].mean()*1000, 2))

print("\nBiggest connectors in each cluster:")
for name in cluster_order: 
    best = clustered[clustered["clusters_name"] == name].nlargest(3, "betweenness")
    print(name, best[["num_teams", "teammates"]].astype(int).to_dict("index"))
    
for k in [4, 5, 6]:
    other_labels = KMeans(n_clusters=k, n_init=10, random_state=414).fit_predict(scaled_players)
    check = pd.DataFrame(index=players.index)
    check["cluster"] = other_labels
    check["minutes"] = players["minutes_per_game"]
    check["top50"] = players.index.isin(top50.index)
    check_summary = check.groupby("cluster")[["minutes"]].mean().round(1)
    check_summary["players"] = check.groupby("cluster").size()
    check_summary["top50"] = check.groupby("cluster")["top50"].sum()
    print("\nk =", k)
    print(check_summary.sort_values("minutes", ascending=False))
    
plt.figure(figsize=(9, 6))
plt.plot(k_values, inertia, marker="o", color = "blue")
plt.title("Elbow Method for Choosing k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.savefig("elbow.png")
plt.show()

plt.figure(figsize=(9, 6))
plt.plot(k_values, silhouette, marker="o", color = "green")
plt.title("Silhouette Scores for Choosing k")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette Score")
plt.savefig("silhouette.png")
plt.show()

chart = summary.loc[cluster_order]
x = range(len(chart))
plt.figure(figsize=(10, 6))
plt.bar([i - 0.2 for i in x], chart["players_share"], width=0.4, label="Players Share")
plt.bar([i + 0.2 for i in x], chart["top50_share"], width=0.4, label="Top 50 Share")
plt.xticks(x, chart.index, rotation=45)
plt.title("Players Share vs Top 50 Share by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Percentage (%)")
plt.legend()
plt.tight_layout()
plt.savefig("players_top50_share.png")
plt.show()

teammates = clustered.groupby(["clusters_name", "journeymen"])["teammates"].mean().unstack().loc[cluster_order]
plt.figure(figsize=(10, 6))
plt.xticks(list(x), cluster_order)
plt.bar([i - 0.2 for i in x], teammates[False], width=0.4, color="orange", label="Fewer than 5 teams")
plt.bar([i + 0.2 for i in x], teammates[True], width=0.4, color="cyan", label="Journeymen (5+ teams)")
plt.title("Average Teammates by Cluster")
plt.ylabel("Different teammates (2015-16 to 2025-26)")
plt.legend()
plt.tight_layout()
plt.savefig("cluster.png")
plt.show()

colors = {"Primary Scorers": "blue", "Starting Big Men": "green", "Rotation Shooters": "orange", "Backup Big Men": "red", "Deep Bench": "purple", "No Cluster": "gray"}
top40 = network_players.nlargest(40, "betweenness").index
small_network = network.subgraph(top40)
layout = nx.spring_layout(small_network, seed=414)

plt.figure(figsize=(12, 16))
nx.draw_networkx_edges(small_network, layout, alpha=0.15)
for name, color in colors.items():
    nodes = [node for node in small_network.nodes() if network_players.loc[node, "clusters_name"] == name]
    nx.draw_networkx_nodes(small_network, layout, nodelist=nodes, node_color=color, label=name)
nx.draw_networkx_labels(small_network, layout, font_size=8)
plt.title("Top 40 Players by Betweenness Centrality")
plt.legend()
plt.savefig("top40_network.png")
plt.show()


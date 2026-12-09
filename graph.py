import json
import heapq

from station import Station
from unionfind import UnionFind


class Graph:
    """Represent the Tube network as a weighted directed graph."""

    def __init__(self):
        """
        Initialise an empty graph.

        Args:
            None.

        Returns:
            None.

        Raises:
            None.
        """
        self.stations = {}
        self.connections = {}
        self.weights = {}

    def add_edge(self, from_id: str, to_id: str, line_id: str) -> None:
        """
        Add a directed connection and calculate its Haversine distance.

        Args:
            from_id (str): The ID of the starting station.
            to_id (str): The ID of the destination station.
            line_id (str): The ID of the Tube line.

        Returns:
            None.

        Raises:
            KeyError: If either station ID is unknown.
        """
        from_station = self.stations[from_id]
        to_station = self.stations[to_id]

        distance = from_station.distance_to(to_station)

        self.connections[from_id].add((to_id, line_id))
        self.weights[(from_id, to_id)] = distance

    def load_line(self, path: str) -> None:
        """
        Load stations and consecutive connections from a Tube line JSON file.

        Args:
            path (str): The path to the Tube line's JSON file.

        Returns:
            None.

        Raises:
            OSError: If the file cannot be opened.
            json.JSONDecodeError: If the file contains invalid JSON.
            KeyError: If required JSON data is missing.
        """
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        line_id = data["lineId"]

        for sequence in data["stopPointSequences"]:
            stops = sequence["stopPoint"]

            for stop in stops:
                station_id = stop["stationId"]

                if station_id not in self.stations:
                    station = Station(
                        station_id=station_id,
                        station_name=stop["name"],
                        interchange_lines=stop["lines"],
                        zones=stop["zone"],
                        lat=stop["lat"],
                        lon=stop["lon"]
                    )

                    self.stations[station_id] = station
                    self.connections[station_id] = set()

            for i in range(len(stops) - 1):
                from_id = stops[i]["stationId"]
                to_id = stops[i + 1]["stationId"]

                self.add_edge(from_id, to_id, line_id)

    def neighbours(self, station_id: str) -> set:
        """
        Return a copy of a station's outgoing neighbour and line pairs.

        Args:
            station_id (str): The ID of the station.

        Returns:
            set: The outgoing (neighbour ID, line ID) pairs.

        Raises:
            KeyError: If station_id is not in the graph.
        """
        return self.connections[station_id].copy()

    def weight(self, from_id: str, to_id: str) -> float:
        """
        Return the stored distance for a directed station pair.

        Args:
            from_id (str): The ID of the starting station.
            to_id (str): The ID of the destination station.

        Returns:
            float: The connection weight in kilometres.

        Raises:
            KeyError: If the connection has no stored weight.
        """
        return self.weights[(from_id, to_id)]

    def __contains__(self, station_id: str) -> bool:
        """
        Check whether a station ID is in the graph.

        Args:
            station_id (str): The ID to check.

        Returns:
            bool: True if the station exists; otherwise False.

        Raises:
            None.
        """
        return station_id in self.stations

    def __len__(self) -> int:
        """
        Return the number of stations in the graph.

        Args:
            None.

        Returns:
            int: The number of stored stations.

        Raises:
            None.
        """
        return len(self.stations)

    def __repr__(self) -> str:
        """
        Return a short description of the graph.

        Args:
            None.

        Returns:
            str: A string containing the station and directed-connection counts.

        Raises:
            None.
        """
        number_of_connections = sum(
            len(neighbour_set)
            for neighbour_set in self.connections.values()
        )

        return (
            f"Graph with {len(self.stations)} stations and "
            f"{number_of_connections} directed connections"
        )

    def _shortest_path(self, source: str, destination: str, use_heuristic: bool = False, excluded_stations: set = None, excluded_lines: set = None, excluded_sections: set = None) -> dict:
        """
        Find a shortest path while applying any supplied restrictions.

        Args:
            source (str): The ID of the starting station.
            destination (str): The ID of the destination station.
            use_heuristic (bool): If True, use A*; otherwise use Dijkstra's algorithm.
            excluded_stations (set): Station IDs that must not be visited.
            excluded_lines (set): Line IDs whose connections must not be used.
            excluded_sections (set): Station sections that must not be used.

        Returns:
            dict: The route and the number of heap pops.

        Raises:
            ValueError: If the source or destination station does not exist.
        """

        if source not in self.stations:
            raise ValueError("Source station does not exist")

        if destination not in self.stations:
            raise ValueError("Destination station does not exist")

        if excluded_stations is None:
            excluded_stations = set()

        if excluded_lines is None:
            excluded_lines = set()

        if excluded_sections is None:
            excluded_sections = set()

        if source in excluded_stations or destination in excluded_stations:
            return {"route": [], "h_pops": 0}

        if source == destination:
            return {"route": [source], "h_pops": 0}

        def heuristic(station_id):
            if use_heuristic:
                return self.stations[station_id].distance_to(
                    self.stations[destination]
                )
            return 0

        distances = {
            station_id: float("inf")
            for station_id in self.stations
        }

        distances[source] = 0
        predecessors = {}

        priority_queue = [
            (heuristic(source), 0, source)
        ]

        h_pops = 0

        while priority_queue:
            priority, current_distance, current_station = heapq.heappop(
                priority_queue
            )
            h_pops += 1

            if current_distance > distances[current_station]:
                continue

            if current_station == destination:
                break

            for neighbour_id, line_id in self.neighbours(current_station):

                if neighbour_id in excluded_stations:
                    continue

                if line_id in excluded_lines:
                    continue

                section = frozenset((current_station, neighbour_id))

                if section in excluded_sections:
                    continue

                new_distance = (
                    current_distance
                    + self.weight(current_station, neighbour_id)
                )

                if new_distance < distances[neighbour_id]:
                    distances[neighbour_id] = new_distance
                    predecessors[neighbour_id] = current_station

                    new_priority = (
                        new_distance + heuristic(neighbour_id)
                    )

                    heapq.heappush(
                        priority_queue,
                        (new_priority, new_distance, neighbour_id)
                    )

        if distances[destination] == float("inf"):
            return {"route": [], "h_pops": 0}

        route = []
        current_station = destination

        while current_station != source:
            route.append(current_station)
            current_station = predecessors[current_station]

        route.append(source)
        route.reverse()

        return {
            "route": route,
            "h_pops": h_pops
        }

    def shortest_path(self, source: str, destination: str, use_heuristic: bool = False) -> dict:
        """
        Find a shortest path using Dijkstra's algorithm or A*.

        Args:
            source (str): The ID of the starting station.
            destination (str): The ID of the destination station.
            use_heuristic (bool): If True, use A*; otherwise use Dijkstra's algorithm.

        Returns:
            dict: The route and the number of heap pops.

        Raises:
            ValueError: If either station does not exist.
        """
        return self._shortest_path(
            source,
            destination,
            use_heuristic=use_heuristic
        )

    def shortest_path_avoiding_stations(self, source: str, destination: str, station_ids, use_heuristic: bool = False) -> dict:
        """
        Find a shortest path that avoids the specified stations.

        Args:
            source (str): The ID of the starting station.
            destination (str): The ID of the destination station.
            station_ids: The station IDs to avoid.
            use_heuristic (bool): If True, use A*; otherwise use Dijkstra's algorithm.

        Returns:
            dict: The route and the number of heap pops.

        Raises:
            ValueError: If either endpoint does not exist.
            TypeError: If station_ids cannot be converted to a set.
        """
        excluded_stations = set(station_ids)

        return self._shortest_path(
            source,
            destination,
            use_heuristic=use_heuristic,
            excluded_stations=excluded_stations
        )

    def shortest_path_avoiding_zone_one(self, source: str, destination: str, use_heuristic: bool = False) -> dict:
        """
        Find a shortest path that avoids all Zone 1 stations.

        Args:
            source (str): The ID of the starting station.
            destination (str): The ID of the destination station.
            use_heuristic (bool): If True, use A*; otherwise use Dijkstra's algorithm.

        Returns:
            dict: The route and the number of heap pops.

        Raises:
            ValueError: If either endpoint does not exist.
        """
        excluded_stations = set()

        for station_id, station in self.stations.items():
            zones = station.zones

            if isinstance(zones, str):
                zone_values = zones.replace(",", " ").split()
            else:
                zone_values = [str(zone) for zone in zones]

            normalised_zones = {
                zone.strip().lower().replace("zone", "").strip()
                for zone in zone_values
            }

            if "1" in normalised_zones:
                excluded_stations.add(station_id)

        return self._shortest_path(
            source,
            destination,
            use_heuristic=use_heuristic,
            excluded_stations=excluded_stations
        )

    def shortest_path_avoiding_lines(self, source: str, destination: str, line_ids, use_heuristic: bool = False) -> dict:
        """
        Find a shortest path that avoids the specified Tube lines.

        Args:
            source (str): The ID of the starting station.
            destination (str): The ID of the destination station.
            line_ids: The line IDs to avoid.
            use_heuristic (bool): If True, use A*; otherwise use Dijkstra's algorithm.

        Returns:
            dict: The route and the number of heap pops.

        Raises:
            ValueError: If either endpoint does not exist.
            TypeError: If line_ids cannot be converted to a set.
        """
        excluded_lines = set(line_ids)

        return self._shortest_path(
            source,
            destination,
            use_heuristic=use_heuristic,
            excluded_lines=excluded_lines
        )

    def shortest_path_avoiding_sections(self, source: str, destination: str, sections, use_heuristic: bool = False) -> dict:
        """
        Find a shortest path that avoids the specified sections in either direction.

        Args:
            source (str): The ID of the starting station.
            destination (str): The ID of the destination station.
            sections: The station-to-station sections to avoid.
            use_heuristic (bool): If True, use A*; otherwise use Dijkstra's algorithm.

        Returns:
            dict: The route and the number of heap pops.

        Raises:
            ValueError: If either endpoint does not exist.
            TypeError: If sections cannot be converted to a set.
        """
        excluded_sections = {
            frozenset(section)
            for section in sections
        }

        return self._shortest_path(
            source,
            destination,
            use_heuristic=use_heuristic,
            excluded_sections=excluded_sections
        )

    def minimum_spanning_tree(self) -> set:
        """
        Return a minimum spanning tree using Kruskal's algorithm.

        Args:
            None.

        Returns:
            set: The (station ID, station ID, weight) edges in the minimum spanning tree.

        Raises:
            None.
        """

        station_ids = sorted(self.stations.keys())

        station_index = {
            station_id: index
            for index, station_id in enumerate(station_ids)
        }

        union_find = UnionFind(len(station_ids))

        # Store each undirected station pair only once.
        # Sorting the IDs gives a consistent edge orientation.
        unique_edges = {}

        for (from_id, to_id), distance in self.weights.items():
            if from_id == to_id:
                continue

            edge = tuple(sorted((from_id, to_id)))

            if edge not in unique_edges:
                unique_edges[edge] = distance
            else:
                unique_edges[edge] = min(
                    unique_edges[edge],
                    distance
                )

        # Sort by weight, then by station IDs for deterministic tie-breaking.
        edges = [
            (distance, from_id, to_id)
            for (from_id, to_id), distance in unique_edges.items()
        ]

        edges.sort(key=lambda edge: (edge[0], edge[1], edge[2]))

        mst = set()

        # Add an edge only if it connects two separate components.
        for distance, from_id, to_id in edges:
            index_from = station_index[from_id]
            index_to = station_index[to_id]

            if union_find.union(index_from, index_to):
                mst.add((from_id, to_id, distance))

                if len(mst) == len(station_ids) - 1:
                    break

        return mst

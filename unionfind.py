class UnionFind:
    """
    Maintain disjoint sets of integer elements.
    """

    def __init__(self, size: int):
        """
        Create the specified number of singleton sets.

        Args:
            size (int): The number of elements, indexed from 0 to size - 1.

        Returns:
            None.

        Raises:
            TypeError: If size is not an integer.
            ValueError: If size is negative.
        """
        if not isinstance(size, int) or isinstance(size, bool):
            raise TypeError("Size must be an integer")

        if size < 0:
            raise ValueError("Size cannot be negative")

        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, i: int) -> int:
        """
        Return the representative of the set containing the given element.

        Args:
            i (int): The element whose set is requested.

        Returns:
            int: The root representative of i's set.

        Raises:
            TypeError: If i is not an integer.
            IndexError: If i is out of range.
        """
        if not isinstance(i, int) or isinstance(i, bool):
            raise TypeError("Index must be an integer")

        if i < 0 or i >= len(self.parent):
            raise IndexError("Index out of range")

        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])

        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        """
        Merge two sets and report whether a merge occurred.

        Args:
            i (int): The first element.
            j (int): The second element.

        Returns:
            bool: True if two sets were merged; otherwise False.

        Raises:
            TypeError: If an index is not an integer.
            IndexError: If an index is out of range.
        """
        root_i = self.find(i)
        root_j = self.find(j)

        if root_i == root_j:
            return False

        if self.size[root_i] < self.size[root_j]:
            root_i, root_j = root_j, root_i

        self.parent[root_j] = root_i
        self.size[root_i] += self.size[root_j]

        return True

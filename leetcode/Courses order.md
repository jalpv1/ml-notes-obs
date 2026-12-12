https://leetcode.com/problems/course-schedule/description/

from collections import defaultdict, deque
from typing import List


class Solution:

    def findOrder(
        self,
        numCourses: int,
        prerequisites: List[List[int]]
    ) -> List[int]:

        # Graph
        graph = defaultdict(list)

        # Indegree count
        indegree = {
            i: 0 for i in range(numCourses)
        }

        # Build graph
        for course, prereq in prerequisites:

            graph[prereq].append(course)

            indegree[course] += 1

        # Start with nodes having no prerequisites
        queue = deque()

        for course in range(numCourses):

            if indegree[course] == 0:
                queue.append(course)

        order = []

        while queue:

            current = queue.popleft()

            # Add to execution order
            order.append(current)

            # Remove outgoing edges
            for neighbor in graph[current]:

                indegree[neighbor] -= 1

                # Dependency resolved
                if indegree[neighbor] == 0:
                    queue.append(neighbor)

        # Cycle detection
        if len(order) == numCourses:
            return order

        return []
        
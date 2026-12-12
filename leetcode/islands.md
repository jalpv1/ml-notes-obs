### LeetCode 200: Number of Islands (Medium)

- **Official Task Description:**
    
    > Given an `m x n` 2D binary grid `grid` which represents a map of `'1'`s (land) and `'0'`s (water), return the number of islands. An island is surrounded by water and is formed by connecting adjacent lands horizontally or vertically.
    
- **ML Narrative Wraps:**
    
    - **Computer Vision Mask Segmentation:** You are parsing raw prediction tensors from an image segmentation model. `1` represents an activated object pixel and `0` represents background. Count the total number of distinct, isolated physical objects detected in the image canvas.
        
    - **Spatial Feature Clustering:** You are implementing a simple grid-based spatial density clustering algorithm. Group contiguous grid squares containing localized data concentrations to identify independent demographic segments.
        
- **Prerequisite Topics to Learn:**
    
    - Matrix/Grid Graphs.
        
    - Connected Components in a grid.
        
    - In-place state modification (marking cells visited to optimize space complexity to $O(1)$).
class Solution:
    def numIslands(self, grid):
        rows = len(grid)
        cols = len(grid[0])

        def dfs(r, c):
            # out of bounds
            if (
                r < 0 or r >= rows or
                c < 0 or c >= cols or
                grid[r][c] == "0"
            ):
                return

            # mark visited
            grid[r][c] = "0"

            dfs(r + 1, c)  # down
            dfs(r - 1, c)  # up
            dfs(r, c + 1)  # right
            dfs(r, c - 1)  # left

        islands = 0

        for r in range(rows):
            for c in range(cols):

                if grid[r][c] == "1":
                    islands += 1
                    dfs(r, c)

        return islands


from collections import deque

class Solution:
    def numIslands(self, grid):
        rows = len(grid)
        cols = len(grid[0])

        islands = 0

        for r in range(rows):
            for c in range(cols):

                if grid[r][c] == "1":
                    islands += 1

                    q = deque([(r, c)])
                    grid[r][c] = "0"

                    while q:
                        row, col = q.popleft()

                        for dr, dc in [
                            (1, 0),
                            (-1, 0),
                            (0, 1),
                            (0, -1)
                        ]:
                            nr = row + dr
                            nc = col + dc

                            if (
                                0 <= nr < rows and
                                0 <= nc < cols and
                                grid[nr][nc] == "1"
                            ):
                                grid[nr][nc] = "0"
                                q.append((nr, nc))

        return islands
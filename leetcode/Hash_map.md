[1189. Maximum Number of Balloons](https://leetcode.com/problems/maximum-number-of-balloons/)
```
class Solution:

    def maxNumberOfBalloons(self, text: str) -> int:

        counts = {}

        for c in text:

            counts[c] = counts.get(c,0) + 1

        print(counts)

        target = "ballon"

        counts_target = {}

        max_letters = 0

        for t_c in target:

            max_letters = counts_target.get(t_c, 0)

            counts_target[t_c] = counts_target.get(t_c, 0)+ 1

        print(counts_target)

        min_number = 100

        for bc in target:

            required = counts_target.get(bc, 0)

            actual =  counts.get(bc, 0)

  

            number = actual//required

            print(number)

            if(min_number>number):

               min_number =  number

  

        return min_number
        
```

```
  
# From the 'Linked List Midpoint' problem.
 def find_middle(head: ListNode) -> ListNode:
  slow = fast = head 
  while fast and fast.next: 
	  slow = slow.next 
	  fast = fast.next.next return slow

```
```
# From the 'Reverse Linked List' problem.

def reverse_list(head: ListNode) -> ListNode: 
	prevNode, currNode = None, head 
	while currNode: 
		nextNode = currNode.next 
		currNode.next = prevNode 
		prevNode = currNode 
		currNode = nextNode 
	return prevNode


```

# Zero Striping
```
from typing import List


def zero_striping_hash_sets(matrix: List[List[int]]) -> None:
    if not matrix or not matrix[0]:
        return

    m, n = len(matrix), len(matrix[0])
    zero_rows, zero_cols = set(), set()

    # Pass 1: Traverse through the matrix to identify the rows and columns
    # containing zeros and store their indexes in the appropriate hash sets.
    for r in range(m):
        for c in range(n):
            if matrix[r][c] == 0:
                zero_rows.add(r)
                zero_cols.add(c)

    # Pass 2: Set any cell in the matrix to zero if its row index is in
    # 'zero_rows' or its column index is in 'zero_cols'.
    for r in range(m):
        for c in range(n):
            if r in zero_rows or c in zero_cols:
                matrix[r][c] = 0
```

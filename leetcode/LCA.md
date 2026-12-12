LeetCode 236 — LCA of a Binary Tree
class Solution:

    def lowestCommonAncestor(self, root, p, q):

        # Base case
        if not root or root == p or root == q:
            return root

        # Search both subtrees
        left = self.lowestCommonAncestor(root.left, p, q)
        right = self.lowestCommonAncestor(root.right, p, q)

        # If both returned something,
        # current node is the LCA
        if left and right:
            return root

        # Otherwise propagate non-null result
        return left if left else right

LeetCode 236 — LCA of a Binary Search Tree
class Solution:

    def lowestCommonAncestor(self, root, p, q):

        if p.val < root.val and q.val < root.val:
            return self.lowestCommonAncestor(root.left, p, q)

        if p.val > root.val and q.val > root.val:
            return self.lowestCommonAncestor(root.right, p, q)

        return root
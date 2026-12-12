class Node:

    def __init__(self,key, value):

        self.key = key

        self.value=value

        self.prev = self.next = None

class LRUCache:

    def __init__(self, capacity: int):

        self.hash_map={}

        self.capacity = capacity

        self.head = Node(-1, -1)

        self.tail = Node(-1,-1)

        self.head.next = self.tail

        self.tail.prev= self.head

  

    def get(self, key: int) -> int:

        if key not in self.hash_map:

            return -1

        self.delete(self.hash_map[key])

        self. add_to_tail(self.hash_map[key])

        return self.hash_map[key].value

  

    def put(self, key: int, value: int) -> None:

        if key in self.hash_map:

            self.delete(self.hash_map[key])

        node = Node(key, value)

        self.hash_map[key] = node

        if self.capacity < len(self.hash_map):

            del self.hash_map[self.head.next.key]

            self.delete(self.head.next)

        self.add_to_tail(self.hash_map[key])

  

    def add_to_tail(self, node: Node):

        prev_node = self.tail.prev

        node.next = self.tail

        self.tail.prev = node

        prev_node.next = node

        node.prev = prev_node

    def delete(self, node: Node):

        prev_node = node.prev

        prev_node.next = node.next

        node.next.prev =  prev_node

  

  
  

# Your LRUCache object will be instantiated and called as such:

# obj = LRUCache(capacity)

# param_1 = obj.get(key)

# obj.put(key,value)
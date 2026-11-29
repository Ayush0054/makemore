words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()
# printing first four words from names.txt
# print(words[:4])
# Bigram -> 2 characters at a time , we are given one character and we have to predict next character in a sequence
# print two consecutive characters for the word  
new = {}
for w in words:
  chs = ['<s>'] + list(w) + ['<e>']
  for ch1, ch2 in zip(chs, chs[1:]):
    bigram = (ch1, ch2)  # making tuple as the key 
    if bigram in new:
       new[bigram] = new[bigram] + 1
    else:
        new[bigram] = 0 + 1

print(sorted(new.items(),key=lambda kv : -kv[1])) # 1 to sort by value , 0 to sort by key

# end char can never be first char of a bigram and start char can never be second char of bigram
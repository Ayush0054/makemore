words = open('neural-network-from-scratch/Makemore/names.txt', 'r').read().splitlines()

print(words[:1])


for w in words[:1]:
  chs = ['.'] + list(w) + ['.']
  for ch1, ch2 in zip(chs, chs[1:]):
    print(ch1,ch2)
n=int(input("Enter the number of arrays (n)"))
l=int(input("Enter the lenght of the array"))

arr=[]

for i in range(n):
    row=list(map(int,input(f"Enter the elements of the array {i+1}: ").split()))
    arr.append(row)
print("\nYour   arrays: ")

for i in range (n):
    print(f"Array{i+1}:{arr[i]}")

mpicc factorial_p.c -lgmp -I/opt/homebrew/include -L/opt/homebrew/lib -o factorial_p
mpirun -np 1 ./factorial_p
mpirun -np 2 ./factorial_p
mpirun -np 3 ./factorial_p
mpirun -np 4 ./factorial_p
mpirun -np 5 ./factorial_p
mpirun -np 6 ./factorial_p
mpirun -np 7 ./factorial_p
mpirun -np 8 ./factorial_p
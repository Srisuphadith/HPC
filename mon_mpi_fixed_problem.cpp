#include <iostream>
#include <random>
#include <mpi.h>
#include <fstream>
#include <iomanip>
#include <string>

#define N_RANDOM 10000000ULL
#define N_ITERATION 10
#define FILE_NAME "./csv/mon_fixed_np.csv"
using namespace std;
int main(int argc, char **argv)
{
    // string filename = "mon_fixed_np" + to_string(size) + ".csv";
    // string filename = "mon_fixed_np.csv";
    ifstream check(FILE_NAME);
    bool exists = check.good(); // true = มีไฟล์
    check.close();
    ofstream file(FILE_NAME, ios::app);
    if (!file)
    {
        cerr << "Create file success!\n";
        return 1;
    }

    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        if (!exists)
        {
            file << "Np,N_Random,Pi,Execution_time\n";
            // cout << "no file";
        }
    }
    for (int j = 0; j < N_ITERATION; j++)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        unsigned long long global_circle_points, global_square_points;
        if (rank == 0)
        {
            unsigned long long n_distribute = N_RANDOM / size;
            int n_reminder = N_RANDOM % size;
            for (int i = 0; i < size; i++)
            {
                int task = (n_reminder > 0) ? n_distribute + 1 : n_distribute;
                n_reminder--;
                MPI_Send(&task, 1, MPI_UNSIGNED_LONG_LONG, i, 0, MPI_COMM_WORLD);
            }
        }

        int rev_task;
        MPI_Recv(&rev_task, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double rand_x, rand_y, origin_dist, pi;
        unsigned long long circle_points = 0;

        random_device rd;
        mt19937 gen(rd());

        for (unsigned long long i = 0; i < rev_task; i++)
        {
            uniform_real_distribution<double> dist(0.0, 1.0);
            rand_x = dist(gen);
            rand_y = dist(gen);

            origin_dist = rand_x * rand_x + rand_y * rand_y;
            if (origin_dist <= 1)
            {
                circle_points++;
            }
            //square_points++;
        }
        MPI_Reduce(&circle_points, &global_circle_points, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        //MPI_Reduce(&square_points, &global_square_points, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        double end = MPI_Wtime();
        double local_time = end - start;
        double max_time;
        MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0)
        {
            float pi = 4.0 * global_circle_points / N_RANDOM;
            file << fixed << setprecision(20); 
            file << size << "," << N_RANDOM << "," << pi << "," << max_time << "\n";
        }
    }
    if (rank == 0)
    {
        file.close();
        cout << "Monte Carlo estimate Pi success! ,N_RANDOM: " << N_RANDOM << "\n";
    }
    MPI_Finalize();
}
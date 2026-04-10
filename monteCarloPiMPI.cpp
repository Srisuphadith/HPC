#include <iostream>
#include <random>
#include <mpi.h>
#include <fstream>
#include <iomanip>

// #define N_RANDOM 18000000000000000000ULL
#define N_ITERATION 1000000ULL
using namespace std;
int main(int argc, char **argv)
{
    ifstream check("./csv/monteMPI.csv");
    bool exists = check.good(); // true = มีไฟล์
    check.close();
    ofstream file("monteMPI.csv", ios::app);

    if (!file)
    {
        cerr << "Create file success!\n";
        return 1;
    }
    if (!exists)
    {
        file << "N_Random,Pi,Execution_time\n";
        // cout << "no file";
    }

    MPI_Init(&argc, &argv);
    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Barrier(MPI_COMM_WORLD);
    double global_start = MPI_Wtime();
    for (unsigned long long j = 1; j <= N_ITERATION; j++)
    {
        double start = MPI_Wtime();
        unsigned long long global_circle_points, global_square_points;

        if (rank == 0)
        {
            unsigned long long n_distribute = j / size;
            int n_reminder = j % size;
            for (int i = 0; i < size; i++)
            {
                int task = (n_reminder > 0) ? n_distribute + 1 : n_distribute;
                n_reminder--;
                MPI_Send(&task, 1, MPI_UNSIGNED_LONG_LONG, i, 0, MPI_COMM_WORLD);
            }
        }

        int rev_task;
        MPI_Recv(&rev_task, 1, MPI_UNSIGNED_LONG_LONG, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        // cout << "rev task:" << rev_task << " rank: " << rank << endl;
        double rand_x, rand_y, origin_dist, pi;
        unsigned long long circle_points = 0, square_points = 0;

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
            square_points++;
        }
        MPI_Reduce(&circle_points, &global_circle_points, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&square_points, &global_square_points, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        double end = MPI_Wtime();
        double local_time = end - start;
        double max_time;
        MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0)
        {
            float pi = 4.0 * global_circle_points / global_square_points;
            // cout << "N_Randmon: " << j << " Pi Value: " << pi << " Execution time (max) = " << max_time << " seconds" << endl;
            file << j << "," << pi << "," << fixed << setprecision(20) << max_time << "\n";
        }
    }
    if (rank == 0)
    {
        double global_end = MPI_Wtime();
        double global_time = global_end - global_start;
        file.close();
        cout << "Monte Carlo estimate Pi success! ,All time spend: " << global_time << " sec ,N_ITERATION: "<< N_ITERATION <<"\n";
    }
    MPI_Finalize();
}
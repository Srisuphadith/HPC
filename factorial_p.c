#include <stdio.h>
#include <mpi.h>
#include <stdlib.h>
#include <gmp.h>
#include <string.h>
#define MIN_N 1000000
#define MAX_N 1000000

int main(int argc, char *argv[])
{
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    FILE *fp = NULL;

    // ===== create csv filename with ranks =====
    if(rank == 0)
    {
        char filename[100];
        sprintf(filename,"factorial_runtime_%d_ranks.csv",size);

        fp = fopen(filename,"w");
        fprintf(fp,"n,ranks,runtime\n");
    }

    for(int n = MIN_N; n <= MAX_N; n++)
    {

        MPI_Bcast(&n,1,MPI_INT,0,MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        // ===== distribute workload =====
        if(rank == 0)
        {
            int baseSize = n / size;
            int r = n % size;
            int initial = 1;

            for(int i = 0;i < size;i++)
            {
                int d = (r - i - 1) >= 0 ? baseSize + 1 : baseSize;
                int final = initial + d - 1;

                MPI_Send(&initial,1,MPI_INT,i,0,MPI_COMM_WORLD);
                MPI_Send(&final,1,MPI_INT,i,1,MPI_COMM_WORLD);

                initial += d;
            }
        }

        int rev_initial, rev_final;

        MPI_Recv(&rev_initial,1,MPI_INT,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
        MPI_Recv(&rev_final,1,MPI_INT,0,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);

        // ===== local factorial using GMP =====
        mpz_t product;
        mpz_init_set_ui(product,1);

        for(int i = rev_initial; i <= rev_final; i++)
        {
            mpz_mul_ui(product,product,i);
        }

        char *str = mpz_get_str(NULL,10,product);
        int len = strlen(str)+1;

        // ===== send result to rank 0 =====
        if(rank != 0)
        {
            MPI_Send(&len,1,MPI_INT,0,2,MPI_COMM_WORLD);
            MPI_Send(str,len,MPI_CHAR,0,3,MPI_COMM_WORLD);
        }
        else
        {
            mpz_t result,temp;
            mpz_init_set_ui(result,1);
            mpz_init(temp);

            mpz_mul(result,result,product);

            for(int i = 1;i < size;i++)
            {
                int rlen;

                MPI_Recv(&rlen,1,MPI_INT,i,2,MPI_COMM_WORLD,MPI_STATUS_IGNORE);

                char *buf = malloc(rlen);

                MPI_Recv(buf,rlen,MPI_CHAR,i,3,MPI_COMM_WORLD,MPI_STATUS_IGNORE);

                mpz_set_str(temp,buf,10);
                mpz_mul(result,result,temp);

                free(buf);
            }

            mpz_clear(result);
            mpz_clear(temp);
        }

        free(str);
        mpz_clear(product);

        MPI_Barrier(MPI_COMM_WORLD);

        double runtime = MPI_Wtime() - start;

        // ===== write csv =====
        if(rank == 0)
        {
            fprintf(fp,"%d,%d,%f\n",n,size,runtime);
        }
    }

    if(rank == 0)
    {
        fclose(fp);
    }

    MPI_Finalize();
    return 0;
}
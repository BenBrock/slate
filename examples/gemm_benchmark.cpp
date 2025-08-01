// ex05_blas.cc
// BLAS routines

/// !!!   Lines between `//---------- begin label`          !!!
/// !!!             and `//---------- end label`            !!!
/// !!!   are included in the SLATE Users' Guide.           !!!

#include <slate/slate.hh>

#include <chrono>
#include <cassert>
#include <vector>

#include <fmt/ranges.h>

#include "util.hh"

int mpi_size = 0;
int mpi_rank = 0;
int grid_p = 0;
int grid_q = 0;

//------------------------------------------------------------------------------
template <typename scalar_type>
void test_gemm(std::size_t m, std::size_t n, std::size_t k, std::size_t nb = 256)
{
    print_func( mpi_rank );

    scalar_type alpha = 1.0, beta = 1.0;

    slate::Matrix<scalar_type> A( m, k, nb, grid_p, grid_q, MPI_COMM_WORLD );
    slate::Matrix<scalar_type> B( k, n, nb, grid_p, grid_q, MPI_COMM_WORLD );
    slate::Matrix<scalar_type> C( m, n, nb, grid_p, grid_q, MPI_COMM_WORLD );
    A.insertLocalTiles(slate::Target::Devices);
    B.insertLocalTiles(slate::Target::Devices);
    C.insertLocalTiles(slate::Target::Devices);
    /*
    random_matrix( A );
    random_matrix( B );
    random_matrix( C );
    */

    assert(blas::get_device_count() == 1);

    slate::Options opts = {
        { slate::Option::Target, slate::Target::Devices },
    };

    std::vector<double> gflops;

    std::size_t n_iterations = 10;

    for (std::size_t i = 0; i < n_iterations; i++) {

      auto begin = std::chrono::high_resolution_clock::now();
      slate::multiply( alpha, A, B, beta, C, opts );
      auto end = std::chrono::high_resolution_clock::now();

      double duration = std::chrono::duration<double>(end - begin).count();

      std::size_t nflops = 2ull * m * n * k + 3ull * m * n;
      double gflop = (nflops * 1e-9) / duration;

      gflops.push_back(gflop);
    }

    if (mpi_rank == 0) {
      fmt::print("GFLOPs: {}\n", gflops);
    }
}

//------------------------------------------------------------------------------
template <typename scalar_type>
void test_all()
{
    test_gemm      < scalar_type >();
}

//------------------------------------------------------------------------------
int main( int argc, char** argv )
{
    try {
      std::size_t m = 32*1024;
      std::size_t n = 32*1024;
      std::size_t k = 32*1024;
        int provided = 0;
        slate_mpi_call(
            MPI_Init_thread( &argc, &argv, MPI_THREAD_MULTIPLE, &provided ) );
        assert( provided == MPI_THREAD_MULTIPLE );

        slate_mpi_call(
            MPI_Comm_size( MPI_COMM_WORLD, &mpi_size ) );

        slate_mpi_call(
            MPI_Comm_rank( MPI_COMM_WORLD, &mpi_rank ) );

        // Determine p-by-q grid for this MPI size.
        grid_size( mpi_size, &grid_p, &grid_q );
        if (mpi_rank == 0) {
            printf( "mpi_size %d, grid_p %d, grid_q %d\n",
                    mpi_size, grid_p, grid_q );
        }

        // so random_matrix is different on different ranks.
        srand( 100 * mpi_rank );

        test_gemm< float >(m, n, k);

        if (mpi_rank == 0)
            printf( "\n" );

        slate_mpi_call(
            MPI_Finalize() );
    }
    catch (std::exception const& ex) {
        fprintf( stderr, "%s", ex.what() );
        return 1;
    }
    return 0;
}

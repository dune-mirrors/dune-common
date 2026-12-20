#include <exception>
#include <iostream>

#include <dune/common/exceptions.hh>
#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>

#include <{{ module.include_dir }}/example.hh>

int main (int argc, char** argv)
{
  try {
    // Initialize MPI, if available
    const auto& mpiHelper = Dune::MPIHelper::instance(argc, argv);
    if (mpiHelper.rank() == 0) {
      std::cout << "This is {{ module.name }} version "
                << {{ module.namespace }}::version() << std::endl;

      Dune::FieldVector<double,3> x{1.0, 2.0, 3.0};
      std::cout << "The sum of the entries of x = [" << x << "] is "
                << {{ module.namespace }}::sum(x) << std::endl;
    }
    return 0;
  }
  catch (const Dune::Exception& e) {
    std::cerr << "Dune reported error: " << e << std::endl;
  }
  catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
  }
  return 1;
}

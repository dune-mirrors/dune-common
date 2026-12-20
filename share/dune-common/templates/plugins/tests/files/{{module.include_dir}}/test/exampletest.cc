#include <vector>

#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>

#include <{{ module.include_dir }}/example.hh>

int main (int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);

  Dune::TestSuite testSuite;

  testSuite.check(!{{ module.namespace }}::version().empty(), "version")
    << "version() returned an empty string";

  Dune::FieldVector<double,3> x{1.0, 2.0, 3.0};
  testSuite.check({{ module.namespace }}::sum(x) == 6.0, "sum(FieldVector)");

  std::vector<int> v{1, 2, 3, 4};
  testSuite.check({{ module.namespace }}::sum(v) == 10, "sum(std::vector)");

  return testSuite.exit();
}

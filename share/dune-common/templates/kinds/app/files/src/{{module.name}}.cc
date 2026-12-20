#include <exception>
#include <iostream>

#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
{% if "dune-grid" in depends_names %}
#include <dune/grid/yaspgrid.hh>
#include <dune/grid/io/file/vtk/vtkwriter.hh>
{% endif %}

int main (int argc, char** argv)
{
  try {
    // Initialize MPI, if available
    const auto& mpiHelper = Dune::MPIHelper::instance(argc, argv);
    if (mpiHelper.rank() == 0) {
      std::cout << "Hello World! This is {{ module.name }}." << std::endl;
      if (Dune::MPIHelper::isFake)
        std::cout << "This is a sequential program." << std::endl;
      else
        std::cout << "Running on " << mpiHelper.size() << " processes." << std::endl;
    }
{% if "dune-grid" in depends_names %}

    // A structured 2d grid of the unit square with 8x8 elements
    using Grid = Dune::YaspGrid<2>;
    Grid grid({1.0, 1.0}, {8, 8});
    const auto gridView = grid.leafGridView();

    double volume = 0.0;
    for (const auto& element : elements(gridView, Dune::Partitions::interior))
      volume += element.geometry().volume();
    volume = gridView.comm().sum(volume);

    if (mpiHelper.rank() == 0)
      std::cout << "The grid has volume " << volume << std::endl;

    // Write the grid to a file for ParaView
    Dune::VTKWriter vtkWriter(gridView);
    vtkWriter.write("{{ module.name }}");
{% endif %}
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

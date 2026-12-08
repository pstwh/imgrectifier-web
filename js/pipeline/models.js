export function modelFiles(config) {
  const { geometry, classifiers, refiners = [] } = config.models;
  const { members = [], ...single } = geometry;
  const files = { ...single, ...classifiers };
  members.forEach((file, index) => {
    files[`member${index}`] = file;
  });
  refiners.forEach((file, index) => {
    files[`refiner${index}`] = file;
  });
  return files;
}

export const ESSENTIAL_MODELS = ['localizer', 'rectifier', 'member0', 'fallback', 'refiner0', 'refiner1', 'orientation'];
export const ON_DEMAND_MODELS = ['fallback_middle', 'elongated', 'global'];
